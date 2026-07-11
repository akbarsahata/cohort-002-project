import { generateObject, ModelMessage } from "ai";
import { google } from "@ai-sdk/google";
import z from "zod";
import { EmailChunk } from "./search";

type ResultWithEmail = {
  email: EmailChunk;
  score: number;
};

export async function rerankEmails(
  results: ResultWithEmail[],
  query: string,
  conversationHistory: ModelMessage[]
): Promise<ResultWithEmail[]> {
  const resultMapByEmailId = new Map<string, ResultWithEmail>();
  for (const result of results) {
    resultMapByEmailId.set(result.email.id, result);
  }

  const rerankedResults = await generateObject({
    model: google("gemini-2.5-flash-lite"),
    schema: z.object({
      emailIds: z
        .array(z.string())
        .describe(
          "The list of email IDs, ordered from most relevant to least relevant based on the query."
        ),
    }),
    system: `You are an assistant that reranks a list of emails based on their relevance to a user's query. Each email has an ID, subject, and a chunk of text. Consider the conversation history to understand the context of the user's query. The user will provide a query, and you will return the list of email IDs ordered from most relevant to least relevant based on the content of the emails and the query. You should be selective and only include chunks that are genuinely helpful for answering the question. If a chunk is only tangentially related or not relevant, exclude its ID.`,
    messages: [
      ...conversationHistory,
      {
        role: "user",
        content: `Here is the user's query: "${query}".
        Here are the emails to rerank: ${Array.from(
          resultMapByEmailId.entries()
        )
          .map(
            ([emailId, result]) =>
              `Email ID: ${emailId}
          Subject: ${result.email.subject}
          <email-content>
              ${result.email.chunk}
          </email-content>`
          )
          .join("\n\n")}`,
      },
    ],
  });

  return rerankedResults.object.emailIds.map((emailId) => {
    const result = resultMapByEmailId.get(emailId);
    if (!result) {
      throw new Error(`Email ID ${emailId} not found in the original results.`);
    }
    return result;
  });
}
