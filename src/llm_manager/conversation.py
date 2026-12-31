from .models import LanguageModel


class Conversation:
    """A chat session between a user and a single language model.

    Attributes:
        conversation_id: A unique identifier for the conversation.
        model: The language model used to answer messages.
        messages: The history of messages, each a dict with "role" and
            "content" keys.
    """

    def __init__(self, conversation_id: int, model: LanguageModel) -> None:
        """Initialize the conversation with an empty history.

        Args:
            conversation_id: A unique identifier for the conversation.
            model: The language model that will answer messages.
        """
        self.conversation_id = conversation_id
        self.model = model
        self.messages: list[dict[str, str]] = []

    def send_message(self, prompt: str) -> str:
        """Send a user message to the model and store both sides.

        Args:
            prompt: The user's message.

        Returns:
            The model's response.

        Raises:
            InvalidPromptError: If the prompt is invalid. Nothing is stored
                in that case.
        """
        response = self.model.generate_response(prompt)
        self.messages.append({"role": "user", "content": prompt})
        self.messages.append({"role": "assistant", "content": response})
        return response

    def display_history(self) -> None:
        """Print the full conversation history, one message per entry."""
        for message in self.messages:
            print(f"{message['role'].capitalize()}: {message['content']}")
