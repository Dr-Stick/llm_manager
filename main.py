from models import LanguageModel, GPTModel, LlamaModel, ModelType, EmbeddingModel
from pricing import PricingPlan
from manager import ModelManager
from conversation import Conversation
from exceptions import InvalidPromptError


def main() -> None:
    """Run comprehensive tests across all system components."""
    standard_plan = PricingPlan(plan_name="Standard", price_per_1000_tokens=0.04)
    local_plan = PricingPlan(plan_name="Local-Free", price_per_1000_tokens=0.0)
    embadding_paln = PricingPlan(plan_name="Embedding", price_per_1000_tokens=0.9)

    gpt = GPTModel(
        model_name="GPT-Model",
        provider="OpenAI",
        max_tokens=4096,
        temperature=0.7,
        api_key="secret_key",
        pricing_plan=standard_plan,
    )

    llama = LlamaModel(
        model_name="Llama-Model",
        provider="Local",
        max_tokens=8192,
        temperature=0.5,
        model_path="/models/llama",
        quantization="4-bit",
        pricing_plan=local_plan,
    )

    print("\n--- Model Information & Magic Methods ---")
    gpt.display_info()
    print(f"Total Models Created: {LanguageModel.get_total_models()}")
    print(f"str: {gpt} | repr: {repr(gpt)} | len: {len(gpt)} | eq: {gpt == llama}\n")

    print("--- Polymorphism & Execution ---")
    models: list[LanguageModel] = [gpt, llama]
    test_prompts = ["Explain OOP", "What is Python?", "How many tokens is this prompt?"]
    for model in models:
        for prompt in test_prompts:
            print(model.generate_response(prompt))
    print()

    print("--- Encapsulation Testing ---")
    print(f"Original GPT temperature: {gpt.temperature}")
    gpt.temperature = 1.2
    print(f"Updated GPT temperature to: {gpt.temperature}")
    print("Try updating GPT temperature to 4.0")
    try:
        gpt.temperature = 4.0
    except ValueError as error:
        print(f"Caught expected temperature error: {error}\n")

    print("--- Exception Handling ---")
    try:
        print(gpt.generate_response("   "))
    except InvalidPromptError as error:
        print(f"Caught expected prompt error: {error}\n")

    print("--- Request Cost Calculation ---")
    gpt.calculate_request_cost("Artificial intelligence is powerful")
    print()

    print("--- Model Manager ---")
    manager = ModelManager()
    manager.add_model(gpt)
    manager.add_model(llama)
    manager.list_models()
    selected = manager.select_model(provider="OpenAI", required_tokens=2048)
    print(f"Selected Model: {selected}\n")

    print("--- Conversation History ---")
    conversation = Conversation(conversation_id=1, model=gpt)
    conversation.send_message("Explain object-oriented programming")
    conversation.display_history()

    print("\n--- Embedding Model ---")
    embedding = EmbeddingModel("Embed-Model", "OpenAI", 8191, 0.0, embadding_paln)
    manager.add_model(embedding)

    print(embedding.generate_response("Hello world"))  # [0.12, 0.45, 0.88, 0.31]
    print(embedding.model_type)  # ModelType.EMBEDDING

    print("\nChat models:")
    manager.list_models(ModelType.CHAT)
    print("\nEmbedding models:")
    manager.list_models(ModelType.EMBEDDING)


if __name__ == "__main__":
    main()
