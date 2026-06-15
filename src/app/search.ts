import { google } from "@ai-sdk/google";
import { cosineSimilarity, embed, embedMany } from "ai";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import fs from "fs/promises";
import BM25 from "okapibm25";
import path from "path";

import {
  ensureEmbeddingsCacheDirectory,
  getCachedEmbedding,
  writeEmbeddingToCache,
} from "./embeddings";

const RRF_K = 60;

export interface Email {
  id: string;
  threadId: string;
  from: string;
  to: string | string[];
  cc?: string[];
  subject: string;
  body: string;
  timestamp: string;
  inReplyTo?: string;
  references?: string[];
  labels?: string[];
  arcId?: string;
  phaseId?: number;
}

export type EmailChunk = {
  id: string;
  subject: string;
  chunk: string;
  index: number;
  totalChunks: number;
  from: string;
  to: string | string[];
  timestamp: string;
};

const textSplitter = new RecursiveCharacterTextSplitter({
  chunkSize: 1000,
  chunkOverlap: 100,
  separators: ["\n\n", "\n", " ", ""],
});

export const chunkEmails = async (emails: Email[]) => {
  const emailsWithChunks: EmailChunk[] = [];
  for (const email of emails) {
    const chunks = await textSplitter.splitText(email.body);

    chunks.forEach((chunk, chunkIndex) => {
      emailsWithChunks.push({
        id: email.id,
        index: chunkIndex,
        subject: email.subject,
        chunk,
        from: email.from,
        to: email.to,
        timestamp: email.timestamp,
        totalChunks: chunks.length,
      });
    });
  }
  return emailsWithChunks;
};

export function reciprocalRankFusion(
  rankedLists: { score: number; emailChunk: EmailChunk }[][]
): { score: number; email: EmailChunk }[] {
  const scoreMap = new Map<string, number>();
  const emailChunkMap = new Map<string, EmailChunk>();

  for (const rankedList of rankedLists) {
    rankedList.forEach(({ emailChunk }, index) => {
      const rrfScore = 1 / (RRF_K + index);
      const existingScore = scoreMap.get(emailChunk.id) || 0;
      // Keep the max RRF score per email (best chunk wins)
      scoreMap.set(emailChunk.id, Math.max(existingScore, rrfScore));
      // Keep the chunk that achieved the best score
      if (rrfScore > existingScore) {
        emailChunkMap.set(emailChunk.id, emailChunk);
      }
    });
  }

  return Array.from(scoreMap.entries())
    .map(([id, score]) => ({ email: emailChunkMap.get(id)!, score }))
    .sort((a, b) => b.score - a.score);
}

export async function searchWithRRF(
  query: string,
  emails: Email[]
): Promise<{ score: number; email: EmailChunk }[]> {
  if (!query.trim()) {
    return [];
  }

  const emailChunks = await chunkEmails(emails);

  const [bm25Results, embeddingResults] = await Promise.all([
    searchWithBM25(query.split(" ").filter(Boolean), emailChunks),
    searchWithEmbeddings(query, emailChunks),
  ]);

  const scoredResults = reciprocalRankFusion([bm25Results, embeddingResults]);

  return scoredResults.sort((a, b) => b.score - a.score);
}

export async function searchWithEmbeddings(
  query: string,
  emailChunks: EmailChunk[]
) {
  const queryEmbedding = await embed({
    model: google.textEmbeddingModel("gemini-embedding-001"),
    value: query,
  });

  const emailEmbeddings = await loadOrGenerateEmbeddings(emailChunks);

  const scoredEmails = emailEmbeddings
    .map(({ id, embedding }) => ({
      score: cosineSimilarity(queryEmbedding.embedding, embedding),
      emailChunk: emailChunks.find((e) => e.id === id)!,
    }))
    .sort((a, b) => b.score - a.score);

  return scoredEmails;
}

const emailChunkToText = (email: EmailChunk) =>
  `${email.subject} ${email.chunk}`;

export async function searchWithBM25(
  keywords: string[],
  emailChunks: EmailChunk[]
) {
  // Combine subject + body for richer text corpus
  const corpus = emailChunks.map(emailChunkToText);

  // BM25 returns score array matching corpus order
  const scores: number[] = (BM25 as any)(corpus, keywords);

  // Map scores to emails, sort descending
  return scores
    .map((score, idx) => ({ score, emailChunk: emailChunks[idx] }))
    .sort((a, b) => b.score - a.score);
}

export async function loadEmails(): Promise<Email[]> {
  const filePath = path.join(process.cwd(), "data", "emails.json");
  const fileContent = await fs.readFile(filePath, "utf-8");
  return JSON.parse(fileContent);
}

export async function loadOrGenerateEmbeddings(
  emailChunks: EmailChunk[]
): Promise<{ id: string; embedding: number[] }[]> {
  await ensureEmbeddingsCacheDirectory();

  const results: { id: string; embedding: number[] }[] = [];
  const uncachedEmailChunks: EmailChunk[] = [];

  // Check cache for each email
  for (const emailChunk of emailChunks) {
    try {
      const cached = await getCachedEmbedding(emailChunkToText(emailChunk));
      if (cached) {
        results.push({ id: emailChunk.id, embedding: cached });
      } else {
        // Cache miss - need to generate
        uncachedEmailChunks.push(emailChunk);
      }
    } catch {
      // Cache miss - need to generate
      uncachedEmailChunks.push(emailChunk);
    }
  }

  // Generate embeddings for uncached email chunks in batches of 99
  if (uncachedEmailChunks.length > 0) {
    console.log(
      `Generating embeddings for ${uncachedEmailChunks.length} email chunks`
    );

    const BATCH_SIZE = 99;
    for (let i = 0; i < uncachedEmailChunks.length; i += BATCH_SIZE) {
      const batch = uncachedEmailChunks.slice(i, i + BATCH_SIZE);
      console.log(
        `Processing batch ${Math.floor(i / BATCH_SIZE) + 1}/${Math.ceil(
          uncachedEmailChunks.length / BATCH_SIZE
        )}`
      );

      const { embeddings } = await embedMany({
        model: google.textEmbeddingModel("gemini-embedding-001"),
        values: batch.map(emailChunkToText),
      });

      // Write batch to cache
      for (let j = 0; j < batch.length; j++) {
        const email = batch[j];
        const embedding = embeddings[j];

        await writeEmbeddingToCache(emailChunkToText(email), embedding);

        results.push({ id: email.id, embedding });
      }
    }
  }

  return results;
}
