from .models import LanguageModel, ModelType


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

    def select_model(
        self,
        provider: str,
        required_tokens: int,
        model_type: ModelType = ModelType.CHAT,
    ) -> LanguageModel | None:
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
                and model.model_type == model_type
            ):
                return model
        return None

    def get_models_by_type(self, model_type: ModelType) -> list[LanguageModel]:
        return [m for m in self.models.values() if m.model_type == model_type]

    def list_models(self, model_type: ModelType | None = None) -> None:
        for model in self.models.values():
            if model_type is None or model.model_type == model_type:
                print(model.model_name)
