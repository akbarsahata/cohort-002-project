// src/app/api/chat/search-tool.ts
import {
  chunkEmails,
  loadEmails,
  reciprocalRankFusion,
  searchWithBM25,
  searchWithEmbeddings,
} from "@/app/search";
import { rerankEmails } from "@/app/rerank";
import { convertToModelMessages, tool, UIMessage } from "ai";
import { z } from "zod";

const NUMBER_PASSED_TO_RERANKER = 30;

export const searchTool = (messages: UIMessage[]) =>
  tool({
    description:
      "Search through emails using a combination of BM25 and embedding-based search with Reciprocal Rank Fusion (RRF) for improved relevance.",
    inputSchema: z.object({
      query: z
        .string()
        .optional()
        .describe("Natural language query to search the emails."),
      keywords: z
        .array(z.string())
        .optional()
        .describe("List of keywords to search the emails using BM25."),
    }),
    outputSchema: z.array(
      z.object({
        id: z.string().describe("Unique identifier of the email."),
        subject: z.string().describe("Subject line of the email."),
        body: z.string().describe("Body content of the email."),
        from: z.string().describe("Sender's email address."),
        to: z.string().describe("Recipient's email address."),
        timestamp: z.string().describe("Timestamp of when the email was sent."),
        score: z
          .number()
          .describe("Relevance score of the email based on the search query."),
      })
    ),
    execute: async ({ query, keywords }) => {
      console.log(
        "Executing search tool with query:",
        query,
        "and keywords:",
        keywords
      );
      const emails = await loadEmails();

      const emailChunks = await chunkEmails(emails);

      const [embeddingResults, bm25Results] = await Promise.all([
        query ? searchWithEmbeddings(query, emailChunks) : [],
        keywords ? searchWithBM25(keywords, emailChunks) : [],
      ]);

      const scoredResults = reciprocalRankFusion([
        embeddingResults.slice(0, NUMBER_PASSED_TO_RERANKER),
        bm25Results.slice(0, NUMBER_PASSED_TO_RERANKER),
      ]);

      scoredResults.sort((a, b) => b.score - a.score);

      const topResultsForReranking = scoredResults.slice(
        0,
        NUMBER_PASSED_TO_RERANKER
      );

      const convoHistory = convertToModelMessages(messages).filter(
        ({ role }) => role === "user" || role === "assistant"
      );

      const rerankedResults = await rerankEmails(
        topResultsForReranking,
        query || keywords?.join(" ") || "",
        convoHistory
      );

      return rerankedResults.map(
        ({ email: { id, subject, chunk, from, to, timestamp }, score }) => ({
          id,
          from,
          to,
          subject,
          body: chunk,
          timestamp: timestamp,
          score: score,
        })
      );
    },
  });
