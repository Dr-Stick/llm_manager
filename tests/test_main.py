from llm_manager.conversation import Conversation
from llm_manager.exceptions import InvalidPromptError
from llm_manager.manager import ModelManager
from llm_manager.models import GPTModel, LanguageModel, LlamaModel
from llm_manager.pricing import PricingPlan


def prompt_float(
    prompt_text: str, min_val: float = 0.0, max_val: float | None = None
) -> float:
    """Prompt the user until they provide a valid float within bounds."""
    while True:
        try:
            val = float(input(prompt_text).strip())
            if val < min_val or (max_val is not None and val > max_val):
                bound_msg = (
                    f">= {min_val}"
                    if max_val is None
                    else f"between {min_val} and {max_val}"
                )
                print(f"Error: Value must be {bound_msg}.")
                continue
            return val
        except ValueError:
            print("Error: Please enter a valid number.")


def prompt_int(prompt_text: str, min_val: int = 1) -> int:
    """Prompt the user until they provide a valid integer."""
    while True:
        try:
            val = int(input(prompt_text).strip())
            if val < min_val:
                print(f"Error: Value must be at least {min_val}.")
                continue
            return val
        except ValueError:
            print("Error: Please enter a valid whole number.")


def prompt_non_empty(prompt_text: str) -> str:
    """Prompt the user until they provide a non-empty string."""
    while True:
        val = input(prompt_text).strip()
        if val:
            return val
        print("Error: Input cannot be empty.")


def create_pricing_plan(pricing_plans: dict[str, PricingPlan]) -> None:
    print("\n--- Create Pricing Plan ---")
    name = prompt_non_empty("Plan Name (e.g., Enterprise): ")
    price = prompt_float("Price per 1,000 tokens ($): ", min_val=0.0)
    pricing_plans[name] = PricingPlan(name, price)
    print(f"Pricing plan '{name}' (${price:.4f}/1k tokens) created.")


def register_model(
    manager: ModelManager,
    pricing_plans: dict[str, PricingPlan],
    conversations: dict[str, Conversation],
    next_conv_id: int,
) -> int:
    print("\n--- Register a Language Model ---")
    print("1. GPTModel (API)")
    print("2. LlamaModel (Local)")
    choice = input("Select model type (1 or 2): ").strip()
    if choice not in ("1", "2"):
        print("Invalid selection. Returning to main menu.")
        return next_conv_id

    name = prompt_non_empty("Model Name (e.g., gpt-4o, llama-3): ")
    provider = prompt_non_empty("Provider (e.g., OpenAI, Meta): ")
    max_tokens = prompt_int("Max Tokens (e.g., 4096): ", min_val=1)
    temperature = prompt_float("Temperature (0.0 to 2.0): ", min_val=0.0, max_val=2.0)

    print("\nAvailable Pricing Plans:")
    plan_names = list(pricing_plans.keys())
    for idx, p_name in enumerate(plan_names, start=1):
        plan_obj = pricing_plans[p_name]
        print(f"  {idx}. {p_name} (${plan_obj.price_per_1000_tokens:.4f} / 1k tokens)")

    plan_idx = prompt_int("Select Pricing Plan number: ", min_val=1)
    if plan_idx > len(plan_names):
        print("Invalid plan selection. Returning to main menu.")
        return next_conv_id
    selected_plan = pricing_plans[plan_names[plan_idx - 1]]

    try:
        if choice == "1":
            api_key = prompt_non_empty("API Key: ")
            model = GPTModel(
                name, provider, max_tokens, temperature, api_key, selected_plan
            )
        else:
            model_path = prompt_non_empty("Model Path (e.g., /models/llama.gguf): ")
            quantization = prompt_non_empty("Quantization (e.g., 4-bit, 8-bit): ")
            model = LlamaModel(
                name,
                provider,
                max_tokens,
                temperature,
                model_path,
                quantization,
                selected_plan,
            )

        manager.add_model(model)
        conversations[model.model_name] = Conversation(next_conv_id, model)
        print(f"Registered '{model}' successfully!")
        return next_conv_id + 1
    except ValueError as e:
        print(f"Failed to create model: {e}")
        return next_conv_id


def view_and_manage_models(
    manager: ModelManager, conversations: dict[str, Conversation]
) -> None:
    print(
        f"\n--- Registered Models (Total Created: {LanguageModel.get_total_models()}) ---"
    )
    if not manager.models:
        print("No models registered yet.")
        return

    for idx, (name, model) in enumerate(manager.models.items(), start=1):
        status = "Active" if model.is_active else "Inactive"
        print(
            f"{idx}. {model} [{model.__class__.__name__}] | "
            f"Max Tokens: {len(model)} | Temp: {model.temperature} | "
            f"Plan: {model.pricing_plan.plan_name} | Status: {status}"
        )

    print("\nOptions:")
    print("  [T] Toggle Active/Inactive status")
    print("  [U] Update model temperature")
    print("  [D] Delete a model")
    print("  [Enter] Return to main menu")
    action = input("Choose an action: ").strip().upper()

    if action in ("T", "U", "D"):
        target_name = input("Enter exact Model Name: ").strip()
        try:
            model = manager.get_model(target_name)
        except KeyError as e:
            print(e)
            return

        if action == "T":
            model.is_active = not model.is_active
            state = "Active" if model.is_active else "Inactive"
            print(f"'{model.model_name}' is now {state}.")
        elif action == "U":
            new_temp = prompt_float(
                "New Temperature (0.0 to 2.0): ", min_val=0.0, max_val=2.0
            )
            model.temperature = new_temp
            print(f"Updated '{model.model_name}' temperature to {model.temperature}.")
        elif action == "D":
            manager.remove_model(target_name)
            conversations.pop(target_name, None)
            print(f"Removed '{target_name}'.")


def find_suitable_model(manager: ModelManager) -> None:
    print("\n--- Smart Model Selector ---")
    provider = prompt_non_empty("Required Provider (case-insensitive): ")
    req_tokens = prompt_int("Minimum Required Tokens: ", min_val=1)

    match = manager.select_model(provider, req_tokens)
    if match:
        print(f"\nMatch Found: {match}")
        print(match.display_info().strip())
    else:
        print("\nNo active model found matching those criteria.")


def chat_with_model(
    manager: ModelManager, conversations: dict[str, Conversation]
) -> None:
    if not manager.models:
        print("\nNo models registered yet. Please register a model first.")
        return

    print("\n--- Available Models ---")
    model_names = list(manager.models.keys())
    for idx, name in enumerate(model_names, start=1):
        m = manager.models[name]
        status = "Active" if m.is_active else "Inactive"
        print(f"  {idx}. {name} ({m.provider}) - [{status}]")

    choice = prompt_int("Select model number to chat with: ", min_val=1)
    if choice > len(model_names):
        print("Invalid selection.")
        return

    selected_model = manager.get_model(model_names[choice - 1])
    if not selected_model.is_active:
        print(
            f"'{selected_model.model_name}' is currently Inactive. Enable it in Manage Models first."
        )
        return

    conv = conversations[selected_model.model_name]
    print(
        f"\n--- Chatting with {selected_model} (Conversation #{conv.conversation_id}) ---"
    )
    print(
        "Commands: '/history' to view full chat history | '/exit' to return to menu\n"
    )

    while True:
        user_input = input("You: ")
        cmd = user_input.strip().lower()

        if cmd == "/exit":
            break
        if cmd == "/history":
            print("\n--- Conversation History ---")
            if not conv.messages:
                print("No messages yet.")
            else:
                conv.display_history()
            print("----------------------------\n")
            continue

        try:
            response = conv.send_message(user_input)
            print(f"\nAssistant:\n{response}")
            selected_model.calculate_request_cost(user_input)
            print()
        except InvalidPromptError as e:
            print(f"Error: {e}\n")


def main() -> None:
    manager = ModelManager()
    pricing_plans: dict[str, PricingPlan] = {
        "Free": PricingPlan("Free", 0.0),
        "Standard": PricingPlan("Standard", 0.02),
    }
    conversations: dict[str, Conversation] = {}
    next_conv_id = 1

    while True:
        print("\n==========================================")
        print("   Language Model Manager & CLI Chat")
        print("==========================================")
        print("1. Create Pricing Plan")
        print("2. Register a Model (GPT / Llama)")
        print("3. View & Manage Registered Models")
        print("4. Smart Model Selector (Search)")
        print("5. Chat with a Model")
        print("6. Exit")
        print("==========================================")

        choice = input("Select an option (1-6): ").strip()

        if choice == "1":
            create_pricing_plan(pricing_plans)
        elif choice == "2":
            next_conv_id = register_model(
                manager, pricing_plans, conversations, next_conv_id
            )
        elif choice == "3":
            view_and_manage_models(manager, conversations)
        elif choice == "4":
            find_suitable_model(manager)
        elif choice == "5":
            chat_with_model(manager, conversations)
        elif choice == "6":
            print("Goodbye!")
            break
        else:
            print("Invalid option. Please enter a number between 1 and 6.")


if __name__ == "__main__":
    main()
