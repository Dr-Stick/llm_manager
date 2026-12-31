"""Interactive terminal application for the Language Model Management System."""

from textwrap import dedent

from llm_manager.conversation import Conversation
from llm_manager.exceptions import InvalidPromptError
from llm_manager.manager import ModelManager
from llm_manager.models import GPTModel, LanguageModel, LlamaModel
from llm_manager.pricing import PricingPlan

MENU = """
========== LLM Manager ==========
1. List models
2. Show model info
3. Chat with a model
4. Calculate request cost
5. Find a model (provider + tokens)
6. Change model temperature
7. Activate / deactivate a model
8. Add a new model
9. Remove a model
0. Exit
=================================
"""


class TerminalApp:
    """A menu-driven terminal interface on top of ModelManager.

    Attributes:
        manager: The ModelManager holding all registered models.
        pricing: The default PricingPlan used for newly added models.
        conversations: Chat sessions keyed by model name, so history is
            kept when you leave and re-enter a chat.
    """

    def __init__(self) -> None:
        """Create the app with a default pricing plan and two demo models."""
        self.pricing = PricingPlan("Standard", 0.02)
        self.manager = ModelManager()
        self.conversations: dict[str, Conversation] = {}
        self._next_conversation_id = 1

        self.manager.add_model(
            GPTModel("GPT-Model", "OpenAI", 4096, 0.7, "secret-key", self.pricing)
        )
        self.manager.add_model(
            LlamaModel(
                "Llama-Model",
                "Local",
                8192,
                0.5,
                "/models/llama",
                "4-bit",
                self.pricing,
            )
        )

    # ---------- helpers ----------
    @staticmethod
    def ask(prompt: str) -> str:
        """Read a line of input and strip surrounding whitespace."""
        return input(prompt).strip()

    @staticmethod
    def ask_number(prompt: str, cast: type = int):
        """Ask until the user enters a valid number.

        Args:
            prompt: The text shown to the user.
            cast: The numeric type to convert to (int or float).

        Returns:
            The converted number.
        """
        while True:
            try:
                return cast(input(prompt).strip())
            except ValueError:
                print(f"Please enter a valid {cast.__name__}.")

    def choose_model(self) -> LanguageModel | None:
        """Show a numbered list of models and let the user pick one.

        Returns:
            The chosen model, or None if there are no models or the
            choice was invalid.
        """
        names = list(self.manager.models)
        if not names:
            print("No models registered yet.")
            return None
        for number, name in enumerate(names, 1):
            model = self.manager.get_model(name)
            status = "active" if model.is_active else "inactive"
            print(f"  {number}. {model} [{status}]")
        choice = self.ask("Choose a model number: ")
        if not choice.isdigit() or not 1 <= int(choice) <= len(names):
            print("Invalid choice.")
            return None
        return self.manager.get_model(names[int(choice) - 1])

    # ---------- menu actions ----------
    def list_models(self) -> None:
        """Print every registered model with its status."""
        print(f"\nTotal models created: {LanguageModel.get_total_models()}")
        if not self.manager.models:
            print("No models registered.")
        for model in self.manager.models.values():
            status = "active" if model.is_active else "inactive"
            print(f"- {model} (max tokens: {len(model)}, {status})")

    def show_info(self) -> None:
        """Print the details of a chosen model."""
        model = self.choose_model()
        if model:
            print(dedent(model.display_info()))

    def chat(self) -> None:
        """Start or resume a chat with a chosen model."""
        model = self.choose_model()
        if model is None:
            return
        if not model.is_active:
            print(f"'{model.model_name}' is inactive. Activate it first.")
            return

        conversation = self.conversations.get(model.model_name)
        if conversation is None:
            conversation = Conversation(self._next_conversation_id, model)
            self._next_conversation_id += 1
            self.conversations[model.model_name] = conversation

        print(f"\nChatting with {model}. Type /history to review, /back to leave.")
        while True:
            prompt = input("You: ")
            if prompt.strip().lower() == "/back":
                return
            if prompt.strip().lower() == "/history":
                conversation.display_history()
                continue
            try:
                response = conversation.send_message(prompt)
                print(f"Assistant: {response}")
            except InvalidPromptError as error:
                print(f"Invalid prompt: {error}")

    def calculate_cost(self) -> None:
        """Calculate and display the cost of a prompt for a chosen model."""
        model = self.choose_model()
        if model:
            prompt = input("Prompt: ")
            try:
                model.calculate_request_cost(prompt)
            except AttributeError:
                print("Prompt must be a string.")

    def find_model(self) -> None:
        """Find an active model matching a provider and token requirement."""
        provider = self.ask("Provider: ")
        tokens = self.ask_number("Required tokens: ")
        model = self.manager.select_models(provider, tokens)
        print(f"Selected: {model}" if model else "No suitable model found.")

    def change_temperature(self) -> None:
        """Change a model's temperature, validating the new value."""
        model = self.choose_model()
        if model:
            print(f"Current temperature: {model.temperature}")
            value = self.ask_number("New temperature (0-2): ", float)
            try:
                model.temperature = value
                print(f"Temperature set to {model.temperature}.")
            except ValueError as error:
                print(error)

    def toggle_active(self) -> None:
        """Flip a model between active and inactive."""
        model = self.choose_model()
        if model:
            model.is_active = not model.is_active
            state = "active" if model.is_active else "inactive"
            print(f"'{model.model_name}' is now {state}.")

    def add_model(self) -> None:
        """Create a GPT or Llama model from user input and register it."""
        kind = self.ask("Type (1 = GPT, 2 = Llama): ")
        if kind not in ("1", "2"):
            print("Invalid type.")
            return
        name = self.ask("Model name: ")
        provider = self.ask("Provider: ")
        max_tokens = self.ask_number("Max tokens: ")
        temperature = self.ask_number("Temperature (0-2): ", float)
        try:
            if kind == "1":
                api_key = self.ask("API key: ")
                model = GPTModel(
                    name, provider, max_tokens, temperature, api_key, self.pricing
                )
            else:
                path = self.ask("Model path: ")
                quantization = self.ask("Quantization (e.g. 4-bit): ")
                model = LlamaModel(
                    name,
                    provider,
                    max_tokens,
                    temperature,
                    path,
                    quantization,
                    self.pricing,
                )
        except ValueError as error:
            print(error)
            return
        self.manager.add_model(model)
        print(f"Added {model}.")

    def remove_model(self) -> None:
        """Remove a chosen model from the manager."""
        model = self.choose_model()
        if model:
            try:
                self.manager.remove_model(model.model_name)
                self.conversations.pop(model.model_name, None)
                print(f"Removed '{model.model_name}'.")
            except KeyError as error:
                print(error)

    # ---------- main loop ----------
    def run(self) -> None:
        """Show the menu repeatedly until the user exits."""
        actions = {
            "1": self.list_models,
            "2": self.show_info,
            "3": self.chat,
            "4": self.calculate_cost,
            "5": self.find_model,
            "6": self.change_temperature,
            "7": self.toggle_active,
            "8": self.add_model,
            "9": self.remove_model,
        }
        while True:
            print(MENU)
            choice = self.ask("Select an option: ")
            if choice == "0":
                print("Goodbye!")
                return
            action = actions.get(choice)
            if action:
                action()
            else:
                print("Invalid option, try again.")


def main() -> None:
    """Run the terminal application, exiting cleanly on Ctrl+C or Ctrl+D."""
    try:
        TerminalApp().run()
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye!")


if __name__ == "__main__":
    main()
