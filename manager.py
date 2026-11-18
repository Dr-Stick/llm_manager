from models import LanguageModel


class ModelManager:
    """Manages a collection of language models, keyed by model name.

    Attributes:
        models: A dictionary mapping model names to model objects.
    """

    def __init__(self) -> None:
        """Initialize the manager with no models."""
        self.models: dict[str, LanguageModel] = {}

    def add_model(self, model: LanguageModel) -> None:
        """Register a model. An existing model with the same name is replaced.

        Args:
            model: The language model to add.
        """
        self.models[model.model_name] = model

    def remove_model(self, model_name: str) -> None:
        """Remove a model by name.

        Args:
            model_name: The name of the model to remove.

        Raises:
            KeyError: If no model with that name is registered.
        """
        if model_name not in self.models:
            raise KeyError(f"Model '{model_name}' not found in manager.")
        del self.models[model_name]

    def get_model(self, model_name: str) -> LanguageModel:
        """Get a model by name.

        Args:
            model_name: The name of the model to retrieve.

        Returns:
            The registered model.

        Raises:
            KeyError: If no model with that name is registered.
        """
        if model_name not in self.models:
            raise KeyError(f"Model '{model_name}' not found in manager.")
        return self.models[model_name]

    def list_models(self) -> None:
        """Print the name of every registered model."""
        for model_name in self.models:
            print(model_name)

    def select_model(self, provider: str, required_tokens: int) -> LanguageModel | None:
        """Select the first suitable model.

        A model is suitable if its provider matches (case-insensitive), its
        max_tokens is at least required_tokens, and it is active.

        Args:
            provider: The provider name to match.
            required_tokens: The minimum token capacity needed.

        Returns:
            The first matching model, or None if there is no match.
        """
        for model in self.models.values():
            if (
                model.provider.lower() == provider.lower()
                and model.max_tokens >= required_tokens
                and model.is_active
            ):
                return model
        return None
