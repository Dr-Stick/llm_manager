from abc import ABC, abstractmethod
from enum import Enum

from .exceptions import InvalidPromptError
from .pricing import PricingPlan
from .tokenizer import Tokenizer


class ModelType(Enum):
    CHAT = "chat"
    EMBEDDING = "embedding"


class LanguageModel(ABC):
    """Abstract base class for all language models.

    It cannot be instantiated directly. Subclasses must implement
    generate_response().

    Attributes:
        total_models: Class attribute counting every model created.
        model_name: The name of the model.
        provider: The company or system providing the model.
        max_tokens: The maximum number of tokens the model supports.
        tokenizer: The model's own Tokenizer (composition).
        pricing_plan: The PricingPlan used for cost calculation (aggregation).
    """

    total_models: int = 0
    model_type: ModelType = ModelType.CHAT

    def __init__(
        self,
        model_name: str,
        provider: str,
        max_tokens: int,
        temperature: float,
        pricing_plan: PricingPlan,
        is_active: bool = True,
    ) -> None:
        """Initialize the model and increase the total model count.

        Args:
            model_name: The name of the model.
            provider: The provider of the model.
            max_tokens: The maximum number of tokens supported.
            temperature: The sampling temperature, between 0 and 2.
            pricing_plan: The pricing plan used to calculate costs.
            is_active: Whether the model is available for use.

        Raises:
            ValueError: If the temperature is outside 0 to 2.
        """
        self.model_name = model_name
        self.provider = provider
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.tokenizer = Tokenizer()
        self.pricing_plan = pricing_plan
        self.__is_active = is_active

        LanguageModel.total_models += 1

    @property
    def is_active(self) -> bool:
        """bool: Whether the model is available for use."""
        return self.__is_active

    @is_active.setter
    def is_active(self, value: bool) -> None:
        """Set whether the model is active. The value is converted to bool."""
        self.__is_active = bool(value)

    @abstractmethod
    def generate_response(self, prompt: str) -> str | list[float]:
        """Generate a simulated response to a prompt.

        Args:
            prompt: The user's prompt.

        Returns:
            The simulated response.

        Raises:
            InvalidPromptError: If the prompt is invalid.
        """
        raise NotImplementedError

    def display_info(self) -> str:
        """Return a formatted description of the model.

        Returns:
            A multi-line string with the name, provider, maximum tokens
            and temperature.
        """
        return f"""
        Model Name: {self.model_name}
        Provider: {self.provider}
        Max Tokens: {self.max_tokens}
        Temperature: {self.temperature}
        """

    @classmethod
    def get_total_models(cls) -> int:
        """Return the total number of models created so far."""
        return cls.total_models

    @staticmethod
    def validate_temperature(temperature: float) -> bool:
        """Check that a temperature is between 0.0 and 2.0 inclusive.

        Args:
            temperature: The value to check.

        Returns:
            True if the value is valid, otherwise False.
        """
        return 0.0 <= temperature <= 2.0

    @property
    def temperature(self) -> float:
        """float: The sampling temperature, always between 0 and 2."""
        return self.__temperature

    @temperature.setter
    def temperature(self, value: float) -> None:
        """Validate and update the temperature.

        Args:
            value: The new temperature.

        Raises:
            ValueError: If the value is below 0 or above 2.
        """
        if not self.validate_temperature(value):
            raise ValueError("Temperature must be between 0 and 2.")
        self.__temperature = value

    def calculate_request_cost(self, prompt: str) -> float:
        """Calculate and display the cost of a prompt.

        Args:
            prompt: The prompt whose tokens are priced.

        Returns:
            The cost of the prompt according to the pricing plan.
        """
        tokens = self.tokenizer.count_tokens(prompt)
        cost = self.pricing_plan.calculate_cost(tokens)
        print(f"Request cost for '{self.model_name}': ${cost:.6f}")
        return cost

    def __repr__(self) -> str:
        """Return a technical representation of the model."""
        return (
            f"{self.__class__.__name__}("
            f"model_name='{self.model_name}', provider='{self.provider}')"
        )

    def __str__(self) -> str:
        """Return a readable description, e.g. 'GPT-Model by OpenAI'."""
        return f"{self.model_name} by {self.provider}"

    def __len__(self) -> int:
        """Return the model's maximum token count."""
        return self.max_tokens

    def __eq__(self, other: object) -> bool:
        """Compare two models by model_name and provider.

        Args:
            other: The object to compare against.

        Returns:
            True if other is a LanguageModel with the same name and provider.
        """
        if not isinstance(other, LanguageModel):
            return False
        return self.model_name == other.model_name and self.provider == other.provider

    def _validate_prompt(self, prompt: str) -> int:
        """Validate a prompt and count its tokens.

        Args:
            prompt: The prompt to validate.

        Returns:
            The number of tokens in the prompt.

        Raises:
            InvalidPromptError: If the prompt is not a string, or is empty
                or only whitespace.
        """
        if not isinstance(prompt, str):
            raise InvalidPromptError("Prompt must be a string.")
        if not prompt.split():
            raise InvalidPromptError("Prompt Cannot be empty.")
        return self.tokenizer.count_tokens(prompt)


class LoggingMixin:
    """Mixin that adds simple logging to a class."""

    def log(self, message: str) -> None:
        """Print a log message.

        Args:
            message: The message to log.
        """
        print(f"[LOG] {message}")


class EmbeddingModel(LanguageModel, LoggingMixin):
    """A simulated embedding model that returns vector representations."""

    model_type: ModelType = ModelType.EMBEDDING

    def generate_response(self, prompt: str) -> list[float]:
        self.log(f"Generating embeddings with {self.model_name}")
        self._validate_prompt(prompt)
        return [0.12, 0.45, 0.88, 0.31]


class GPTModel(LanguageModel, LoggingMixin):
    """A simulated GPT model that is accessed through an API.

    Attributes:
        api_key: The API key used to authenticate requests.
    """

    def __init__(
        self,
        model_name: str,
        provider: str,
        max_tokens: int,
        temperature: float,
        api_key: str,
        pricing_plan: PricingPlan,
    ) -> None:
        """Initialize the GPT model.

        Args:
            model_name: The name of the model.
            provider: The provider of the model.
            max_tokens: The maximum number of tokens supported.
            temperature: The sampling temperature, between 0 and 2.
            api_key: The API key used to authenticate requests.
            pricing_plan: The pricing plan used to calculate costs.
        """
        super().__init__(model_name, provider, max_tokens, temperature, pricing_plan)
        self.api_key = api_key

    def generate_response(self, prompt: str) -> str:
        """Log the request and generate a simulated GPT response.

        Args:
            prompt: The user's prompt.

        Returns:
            The simulated response with the input token count.

        Raises:
            InvalidPromptError: If the prompt is invalid.
        """
        self.log(f"Sending request to {self.model_name}")
        token_count = self._validate_prompt(prompt)
        return f"GPT API response to: {prompt}\nInput tokens: {token_count}"


class LlamaModel(LanguageModel, LoggingMixin):
    """A simulated Llama model that runs locally.

    Attributes:
        model_path: The location of the model files.
        quantization: The quantization level, e.g. "4-bit".
    """

    def __init__(
        self,
        model_name: str,
        provider: str,
        max_tokens: int,
        temperature: float,
        model_path: str,
        quantization: str,
        pricing_plan: PricingPlan,
    ) -> None:
        """Initialize the Llama model.

        Args:
            model_name: The name of the model.
            provider: The provider of the model.
            max_tokens: The maximum number of tokens supported.
            temperature: The sampling temperature, between 0 and 2.
            model_path: The location of the model files.
            quantization: The quantization level, e.g. "4-bit".
            pricing_plan: The pricing plan used to calculate costs.
        """
        super().__init__(model_name, provider, max_tokens, temperature, pricing_plan)
        self.model_path = model_path
        self.quantization = quantization

    def generate_response(self, prompt: str) -> str:
        """Generate a simulated local Llama response.

        Args:
            prompt: The user's prompt.

        Returns:
            The simulated response with the input token count.

        Raises:
            InvalidPromptError: If the prompt is invalid.
        """
        token_count = self._validate_prompt(prompt)
        return f"Local Llama response to: {prompt}\nInput tokens: {token_count}"
