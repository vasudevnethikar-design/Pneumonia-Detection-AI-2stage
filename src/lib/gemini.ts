import { GoogleGenAI, Type } from "@google/genai";

const ai = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY || "" });

export interface Stage1Result {
  classification: "chest_xray" | "other_xray" | "non_xray";
  confidence: number;
  reasoning: string;
}

export interface Stage2Result {
  diagnosis: "pneumonia" | "normal";
  confidence: number;
  findings: string;
  severity: "low" | "moderate" | "high" | "none";
}

export async function classifyImage(base64Image: string, mimeType: string): Promise<Stage1Result> {
  const response = await ai.models.generateContent({
    model: "gemini-3-flash-preview",
    contents: [
      {
        parts: [
          {
            inlineData: {
              data: base64Image,
              mimeType: mimeType,
            },
          },
          {
            text: `You are a medical imaging classifier. Analyze the provided image.
Is it a chest X-ray (lungs), another type of X-ray (like hand, leg, etc.), or not an X-ray at all?
Respond ONLY with a JSON object.`,
          },
        ],
      },
    ],
    config: {
      responseMimeType: "application/json",
      responseSchema: {
        type: Type.OBJECT,
        properties: {
          classification: {
            type: Type.STRING,
            enum: ["chest_xray", "other_xray", "non_xray"],
          },
          confidence: { type: Type.NUMBER },
          reasoning: { type: Type.STRING },
        },
        required: ["classification", "confidence", "reasoning"],
      },
    },
  });

  return JSON.parse(response.text);
}

export async function detectPneumonia(base64Image: string, mimeType: string): Promise<Stage2Result> {
  const response = await ai.models.generateContent({
    model: "gemini-3-flash-preview",
    contents: [
      {
        parts: [
          {
            inlineData: {
              data: base64Image,
              mimeType: mimeType,
            },
          },
          {
            text: `You are a radiologist. Analyze this chest X-ray.
Does it show signs of Pneumonia or is it Normal?
Respond ONLY with a JSON object.`,
          },
        ],
      },
    ],
    config: {
      responseMimeType: "application/json",
      responseSchema: {
        type: Type.OBJECT,
        properties: {
          diagnosis: {
            type: Type.STRING,
            enum: ["pneumonia", "normal"],
          },
          confidence: { type: Type.NUMBER },
          findings: { type: Type.STRING },
          severity: {
            type: Type.STRING,
            enum: ["low", "moderate", "high", "none"],
          },
        },
        required: ["diagnosis", "confidence", "findings", "severity"],
      },
    },
  });

  return JSON.parse(response.text);
}
