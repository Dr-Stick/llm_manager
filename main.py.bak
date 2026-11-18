from models import LanguageModel, GPTModel, LlamaModel
from pricing import PricingPlan
from manager import ModelManager
from conversation import Conversation
from exceptions import InvalidPromptError


def main():

    pricing = PricingPlan(plan_name="Standard", price_per_1000_tokens=0.02)

    gpt = GPTModel(
        model_name="GPT-Model",
        provider="OpenAI",
        max_tokens=4096,
        temperature=0.7,
        api_key="secret-key",
        pricing_plan=pricing,
    )

    llama = LlamaModel(
        model_name="Llama-Model",
        provider="Local",
        max_tokens=8192,
        temperature=0.5,
        model_path="/models/llama",
        quantization="4-bit",
        pricing_plan=pricing,
    )

    manager = ModelManager()

    manager.add_model(gpt)
    manager.add_model(llama)

    conversation = Conversation(conversation_id=1, model=gpt)

    conversation.send_message("Explain object-oriented programming")

    conversation.display_history()


if __name__ == "__main__":
    main()
