
import gradio as gr

from .conversation import Conversation
from .exceptions import InvalidPromptError
from .manager import ModelManager
from .models import GPTModel, LlamaModel
from .pricing import PricingPlan


def initial_state():
    manager = ModelManager()
    plan = PricingPlan("Standard", 0.02)

    manager.add_model(
        GPTModel("GPT-Model", "OpenAI", 4096, 0.7, "demo-key", plan)
    )
    manager.add_model(
        LlamaModel(
            "Llama-Model", "Local", 8192, 0.5,
            "/models/llama", "4-bit", plan
        )
    )

    return {
        "manager": manager,
        "conversations": {},
        "next_id": 1
    }


def model_names(state, active_only=False):
    models = list(state["manager"].models.values())

    if active_only:
        models = [m for m in models if m.is_active]

    return [m.model_name for m in models]


def choices_update(names, current=None):
    value = current if current in names else (names[0] if names else None)
    return gr.update(choices=names, value=value)


def dashboard(state):
    models = list(state["manager"].models.values())

    summary = (
        f"**{len(models)}** models  ·  "
        f"**{sum(m.is_active for m in models)}** active  ·  "
        f"**{len({m.provider for m in models})}** providers"
    )

    if not models:
        return summary, "No models available."

    rows = [
        "| Name | Type | Provider | Max tokens | Temperature | Status |",
        "|---|---|---|---:|---:|---|"
    ]

    for m in models:
        rows.append(
            f"| {m.model_name} "
            f"| {type(m).__name__} "
            f"| {m.provider} "
            f"| {m.max_tokens:,} "
            f"| {m.temperature:.1f} "
            f"| {'Active' if m.is_active else 'Inactive'} |"
        )

    return summary, "\n".join(rows)


def sync(state):
    summary, table = dashboard(state)

    return (
        summary,
        table,
        choices_update(model_names(state, True)),
        choices_update(model_names(state)),
        choices_update(
            sorted({
                m.provider
                for m in state["manager"].models.values()
            })
        )
    )


def history_for(state, name):
    if not name:
        return [], ""

    model = state["manager"].get_model(name)

    if model is None:
        return [], ""

    conversation = state["conversations"].get(name)

    messages = conversation.messages if conversation else []

    details = (
        f"{model.provider} · "
        f"{model.max_tokens:,} max tokens · "
        f"Temperature {model.temperature:.1f}"
    )

    return list(messages), details


def send(state, name, prompt):
    if not name:
        return state, [], "", "Select a model."

    model = state["manager"].get_model(name)

    if model is None or not model.is_active:
        return state, [], prompt, "This model is unavailable."

    if name not in state["conversations"]:
        state["conversations"][name] = Conversation(
            state["next_id"], model
        )
        state["next_id"] += 1

    conversation = state["conversations"][name]

    try:
        # Calls the selected model's generate_response()
        # through the Conversation object.
        response = conversation.send_message(prompt)

        # Ensure the conversation contains the returned response.
        # This expects Conversation.messages to use
        # Gradio's role/content message format.
        messages = list(conversation.messages)

        tokens = model.tokenizer.count_tokens(prompt)
        cost = model.pricing_plan.calculate_cost(tokens)

        request_info = (
            f"Tokens: {tokens}  ·  "
            f"Estimated cost: ${cost:.6f}"
        )

        return state, messages, "", request_info

    except (InvalidPromptError, ValueError) as exc:
        return (
            state,
            list(conversation.messages),
            prompt,
            str(exc)
        )


def clear_chat(state, name):
    if name:
        state["conversations"].pop(name, None)

    return state, [], ""


def add_model(
    state, kind, name, provider,
    max_tokens, temperature, price,
    extra, quantization
):
    name = name.strip()
    provider = provider.strip()

    if not name or not provider:
        return state, "Model name and provider are required."

    if state["manager"].get_model(name):
        return state, "A model with this name already exists."

    try:
        plan = PricingPlan("Custom", float(price))

        if kind == "GPT":
            model = GPTModel(
                name, provider, int(max_tokens),
                float(temperature), extra, plan
            )
        else:
            model = LlamaModel(
                name, provider, int(max_tokens),
                float(temperature), extra,
                quantization, plan
            )

        state["manager"].add_model(model)

        return state, f"Added {name}."

    except (ValueError, TypeError) as exc:
        return state, str(exc)


def load_settings(state, name):
    model = state["manager"].get_model(name) if name else None

    if not model:
        return 0.7, True

    return float(model.temperature), bool(model.is_active)


def save_settings(state, name, temperature, active):
    model = state["manager"].get_model(name) if name else None

    if not model:
        return state, "Select a model."

    try:
        # These assignments call the property setters.
        model.temperature = float(temperature)
        model.is_active = bool(active)

        return state, "Settings saved."

    except ValueError as exc:
        return state, str(exc)


def remove_model(state, name):
    if not name:
        return state, "Select a model."

    state["manager"].remove_model(name)
    state["conversations"].pop(name, None)

    return state, f"Removed {name}."


def select_model(state, provider, tokens):
    match = (
        state["manager"].select_model(provider, int(tokens))
        if provider else None
    )

    return match.model_name if match else "No matching model found."


with gr.Blocks(title="Model Manager") as demo:
    state = gr.State(initial_state)

    gr.Markdown("# Model Manager")

    with gr.Tabs():

        # ---------------- DASHBOARD ----------------

        with gr.Tab("Dashboard"):
            summary = gr.Markdown()
            catalog = gr.Markdown()

            refresh = gr.Button(
                "Refresh",
                variant="secondary"
            )

        # ---------------- MODEL TESTING ----------------

        with gr.Tab("Model testing"):
            play_model = gr.Dropdown(
                label="Model",
                choices=[]
            )

            model_details = gr.Markdown()

            chat = gr.Chatbot(
                label="Conversation",
                height=360
            )

            prompt = gr.Textbox(
                label="Prompt",
                lines=3,
                placeholder="Enter a message..."
            )

            with gr.Row():
                send_button = gr.Button(
                    "Send",
                    variant="primary"
                )

                clear_button = gr.Button(
                    "Clear conversation"
                )

            request_info = gr.Markdown()

        # ---------------- MODEL MANAGEMENT ----------------

        with gr.Tab("Model Management"):

            gr.Markdown("### Add model")

            with gr.Row():
                kind = gr.Dropdown(
                    ["GPT", "Llama"],
                    value="GPT",
                    label="Type"
                )

                name = gr.Textbox(
                    label="Model name"
                )

                provider = gr.Textbox(
                    label="Provider",
                    value="OpenAI"
                )

            with gr.Row():
                max_tokens = gr.Number(
                    label="Max tokens",
                    value=4096,
                    minimum=1,
                    precision=0
                )

                temperature = gr.Slider(
                    0, 2,
                    value=0.7,
                    step=0.1,
                    label="Temperature"
                )

                price = gr.Number(
                    label="Price per 1,000 tokens ($)",
                    value=0.02,
                    minimum=0
                )

            with gr.Row():
                extra = gr.Textbox(
                    label="API key / model path",
                    value="demo-key"
                )

                quantization = gr.Dropdown(
                    ["4-bit", "8-bit", "16-bit", "None"],
                    value="4-bit",
                    label="Quantization (Llama)"
                )

            add_button = gr.Button(
                "Add model",
                variant="primary"
            )

            add_status = gr.Markdown()

            # ---------------- EDIT MODEL ----------------

            gr.Markdown("### Edit model")

            edit_model = gr.Dropdown(
                label="Model",
                choices=[]
            )

            with gr.Row():
                edit_temp = gr.Slider(
                    0, 2,
                    value=0.7,
                    step=0.1,
                    label="Temperature"
                )

                edit_active = gr.Checkbox(
                    label="Active",
                    value=True
                )

            with gr.Row():
                save_button = gr.Button(
                    "Save settings",
                    variant="primary"
                )

                remove_button = gr.Button(
                    "Remove model",
                    variant="secondary"
                )

            edit_status = gr.Markdown()

            # ---------------- AUTOMATIC SELECTION ----------------

            gr.Markdown("### Automatic selection")

            with gr.Row():
                select_provider = gr.Dropdown(
                    label="Provider",
                    choices=[]
                )

                required_tokens = gr.Number(
                    label="Required tokens",
                    value=3000,
                    minimum=1,
                    precision=0
                )

            find_button = gr.Button("Find model")
            selection_result = gr.Markdown()

    # ---------------- EVENTS ----------------

    all_sync_outputs = [
        summary,
        catalog,
        play_model,
        edit_model,
        select_provider
    ]

    demo.load(
        sync,
        inputs=state,
        outputs=all_sync_outputs
    )

    refresh.click(
        sync,
        inputs=state,
        outputs=all_sync_outputs
    )

    play_model.change(
        history_for,
        inputs=[state, play_model],
        outputs=[chat, model_details]
    )

    send_button.click(
        send,
        inputs=[state, play_model, prompt],
        outputs=[state, chat, prompt, request_info]
    )

    prompt.submit(
        send,
        inputs=[state, play_model, prompt],
        outputs=[state, chat, prompt, request_info]
    )

    clear_button.click(
        clear_chat,
        inputs=[state, play_model],
        outputs=[state, chat, request_info]
    )

    add_button.click(
        add_model,
        inputs=[
            state, kind, name, provider,
            max_tokens, temperature, price,
            extra, quantization
        ],
        outputs=[state, add_status]
    ).then(
        sync,
        inputs=state,
        outputs=all_sync_outputs
    )

    edit_model.change(
        load_settings,
        inputs=[state, edit_model],
        outputs=[edit_temp, edit_active]
    )

    save_button.click(
        save_settings,
        inputs=[
            state, edit_model,
            edit_temp, edit_active
        ],
        outputs=[state, edit_status]
    ).then(
        sync,
        inputs=state,
        outputs=all_sync_outputs
    )

    remove_button.click(
        remove_model,
        inputs=[state, edit_model],
        outputs=[state, edit_status]
    ).then(
        sync,
        inputs=state,
        outputs=all_sync_outputs
    )

    find_button.click(
        select_model,
        inputs=[
            state,
            select_provider,
            required_tokens
        ],
        outputs=selection_result
    )


def launch() -> None:
    """Launch the Gradio application."""
    demo.launch()


if __name__ == "__main__":
    launch()
