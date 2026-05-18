import { google } from "@ai-sdk/google";
import { cosineSimilarity, embed, embedMany } from "ai";
import fs from "fs/promises";
import BM25 from "okapibm25";
import path from "path";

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

export function reciprocalRankFusion(
  rankedLists: { score: number; email: Email }[][]
): { score: number; email: Email }[] {
  const scoreMap = new Map<string, number>();
  const emailMap = new Map<string, Email>();

  for (const rankedList of rankedLists) {
    rankedList.forEach(({ email }, index) => {
      const existingScore = scoreMap.get(email.id) || 0;
      scoreMap.set(email.id, existingScore + 1 / (RRF_K + index));
      emailMap.set(email.id, email);
    });
  }

  return Array.from(scoreMap.entries())
    .map(([id, score]) => ({ email: emailMap.get(id)!, score }))
    .sort((a, b) => b.score - a.score);
}

export async function searchWithRRF(
  query: string,
  emails: Email[]
): Promise<{ score: number; email: Email }[]> {
  if (!query.trim()) {
    return [];
  }

  const searchResults = await Promise.all([
    searchWithBM25(query.split(" ").filter(Boolean), emails),
    searchWithEmbeddings(query, emails),
  ]);

  const scoredResults = reciprocalRankFusion(searchResults);

  return scoredResults.sort((a, b) => b.score - a.score);
}

export async function searchWithEmbeddings(query: string, emails: Email[]) {
  const queryEmbedding = await embed({
    model: google.textEmbeddingModel("gemini-embedding-001"),
    value: query,
  });

  const emailEmbeddings = await loadOrGenerateEmbeddings(emails);

  const scoredEmails = emailEmbeddings
    .map(({ id, embedding }, idx) => ({
      id,
      score: cosineSimilarity(queryEmbedding.embedding, embedding),
      email: emails.find((e) => e.id === id)!,
    }))
    .sort((a, b) => b.score - a.score);

  return scoredEmails;
}

export async function searchWithBM25(keywords: string[], emails: Email[]) {
  // Combine subject + body for richer text corpus
  const corpus = emails.map((email) => `${email.subject} ${email.body}`);

  // BM25 returns score array matching corpus order
  const scores: number[] = (BM25 as any)(corpus, keywords);

  // Map scores to emails, sort descending
  return scores
    .map((score, idx) => ({ score, email: emails[idx] }))
    .sort((a, b) => b.score - a.score);
}

export async function loadEmails(): Promise<Email[]> {
  const filePath = path.join(process.cwd(), "data", "emails.json");
  const fileContent = await fs.readFile(filePath, "utf-8");
  return JSON.parse(fileContent);
}

const CACHE_DIR = path.join(process.cwd(), "data", "embeddings");

const CACHE_KEY = "google-text-embedding-004";

const getEmbeddingFilePath = (id: string) =>
  path.join(CACHE_DIR, `${CACHE_KEY}-${id}.json`);

export async function loadOrGenerateEmbeddings(
  emails: Email[]
): Promise<{ id: string; embedding: number[] }[]> {
  // Ensure cache directory exists
  await fs.mkdir(CACHE_DIR, { recursive: true });

  const results: { id: string; embedding: number[] }[] = [];
  const uncachedEmails: Email[] = [];

  // Check cache for each email
  for (const email of emails) {
    try {
      const cached = await fs.readFile(getEmbeddingFilePath(email.id), "utf-8");
      const data = JSON.parse(cached);
      results.push({ id: email.id, embedding: data.embedding });
    } catch {
      // Cache miss - need to generate
      uncachedEmails.push(email);
    }
  }

  // Generate embeddings for uncached emails in batches of 99
  if (uncachedEmails.length > 0) {
    console.log(`Generating embeddings for ${uncachedEmails.length} emails`);

    const BATCH_SIZE = 99;
    for (let i = 0; i < uncachedEmails.length; i += BATCH_SIZE) {
      const batch = uncachedEmails.slice(i, i + BATCH_SIZE);
      console.log(
        `Processing batch ${Math.floor(i / BATCH_SIZE) + 1}/${Math.ceil(
          uncachedEmails.length / BATCH_SIZE
        )}`
      );

      const { embeddings } = await embedMany({
        model: google.textEmbeddingModel("gemini-embedding-001"),
        values: batch.map((e) => `${e.subject} ${e.body}`),
      });

      // Write batch to cache
      for (let j = 0; j < batch.length; j++) {
        const email = batch[j];
        const embedding = embeddings[j];

        await fs.writeFile(
          getEmbeddingFilePath(email.id),
          JSON.stringify({ id: email.id, embedding })
        );

        results.push({ id: email.id, embedding });
      }
    }
  }

  return results;
}
