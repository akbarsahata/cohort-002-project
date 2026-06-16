// src/app/api/chat/search-tool.ts
import {
  chunkEmails,
  loadEmails,
  reciprocalRankFusion,
  searchWithBM25,
  searchWithEmbeddings,
} from "@/app/search";
import { tool } from "ai";
import { z } from "zod";

export const searchTool = tool({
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

    const results = await Promise.all([
      query ? searchWithEmbeddings(query, emailChunks) : [],
      keywords ? searchWithBM25(keywords, emailChunks) : [],
    ]);

    const scoredResults = reciprocalRankFusion(results);

    scoredResults.sort((a, b) => b.score - a.score);

    return scoredResults.map(
      ({ email: { id, from, to, subject, chunk, timestamp }, score }) => ({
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
