import os
from typing import Dict, Any

class LLMClient:
    """
    Client for interacting with LLM providers (Gemini, OpenAI, or a Mock/Demo client).
    """
    def __init__(self, provider: str = "gemini", api_key: str = None):
        self.provider = provider.lower()
        self.api_key = api_key
        
        # Load API keys from environment if not explicitly provided
        if not self.api_key:
            if self.provider == "gemini":
                self.api_key = os.getenv("GEMINI_API_KEY")
            elif self.provider == "openai":
                self.api_key = os.getenv("OPENAI_API_KEY")

        # If no API key is found, switch to demo mode
        if not self.api_key and self.provider != "demo":
            print(f"Warning: No API key found for provider '{self.provider}'. Switching to Demo/Mock Mode.")
            self.provider = "demo"

    def generate_response(self, system_instruction: str, prompt: str, temperature: float = 0.3) -> str:
        """
        Sends system instructions and prompt to the chosen LLM provider and returns response text.
        """
        if self.provider == "gemini":
            return self._call_gemini(system_instruction, prompt, temperature)
        elif self.provider == "openai":
            return self._call_openai(system_instruction, prompt, temperature)
        else:
            return self._call_demo(system_instruction, prompt)

    def _call_gemini(self, system_instruction: str, prompt: str, temperature: float) -> str:
        """Calls Google's Gemini API."""
        try:
            from google import genai

            client = genai.Client(api_key=self.api_key)

            response = client.models.generate_content(
                model="gemini-3.5-flash",
                contents=f"{system_instruction}\n\n{prompt}"
            )

            return response.text

        except Exception as e:
            print(f"Error calling Gemini API: {e}. Falling back to Demo Mode.")
            return f"[Gemini Error: {e}]\n\n" + self._call_demo(system_instruction, prompt)

    def _call_openai(self, system_instruction: str, prompt: str, temperature: float) -> str:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=self.api_key)

            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature
            )

            return response.choices[0].message.content

        except Exception as e:
            print(f"Error calling OpenAI API: {e}. Falling back to Demo Mode.")
            return f"[OpenAI Error: {e}]\n\n" + self._call_demo(system_instruction, prompt)

    def _call_demo(self, system_instruction: str, prompt: str) -> str:
        """
        Mock LLM response for demonstration purposes when no API key is available.
        Extracts information from the prompt to construct a logical answer.
        """
        # The prompt will contain the retrieved chunks. We can do simple extraction for demo.
        response = [
            "🤖 **[DEMO MODE: Running without API Key]**",
            "This is a synthesized answer generated locally from your uploaded context chunks:",
            ""
        ]
        
        # Simple extraction of context content from prompt text
        context_block = ""
        if "Context:" in prompt:
            context_block = prompt.split("Context:")[1].split("Question:")[0].strip()
        elif "CONTEXT:" in prompt:
            context_block = prompt.split("CONTEXT:")[1].split("QUESTION:")[0].strip()
            
        if context_block:
            # Clean up block lines
            lines = [l.strip() for l in context_block.split("\n") if l.strip()]
            snippets = []
            for line in lines[:4]: # Take first few snippets
                if line.startswith("-") or line.startswith("["):
                    snippets.append(line)
                elif len(line) > 30:
                    snippets.append(f"• {line[:120]}...")
            
            if snippets:
                response.append("Based on the provided document references, I found these key points:")
                response.extend(snippets)
            else:
                response.append("The document context contains material, but I was unable to parse it cleanly. Here is the direct context block:")
                response.append(f"```text\n{context_block[:400]}...\n```")
        else:
            response.append("No context documents were found or provided to answer this question. Please upload slides/notes under the Teacher Dashboard tab first!")
            
        response.append("\n*Note: To receive full generative AI responses, please configure your `GEMINI_API_KEY` or `OPENAI_API_KEY` in the `.env` file.*")
        return "\n".join(response)
