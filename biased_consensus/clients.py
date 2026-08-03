import os

from openai import AsyncOpenAI


def _client(key_name, *, base_url=None, timeout=60):
    api_key = os.environ.get(key_name)
    if not api_key:
        raise RuntimeError(f"Set {key_name} before running this model provider.")
    return AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=2)


async def async_generate_answer(answer_context, model, temperature, top_p, logit_bias=None, seed=None):
    if "gpt" in model or "o1-" in model or "o3-" in model:
        client = _client("OPENAI_API_KEY", timeout=120)
        model_id = model

    elif model.startswith("Mistral-"):
        model_id = "mistralai/" + model
        client = _client("TOGETHER_API_KEY", base_url="https://api.together.xyz/v1")

    elif "-Turbo" in model:
        model_id = "meta-llama/" + model
        client = _client("TOGETHER_API_KEY", base_url="https://api.together.xyz/v1")

    else:
        client = _client("FIREWORKS_API_KEY", base_url="https://api.fireworks.ai/inference/v1")
        model_id = f"accounts/fireworks/models/{model}"

    if logit_bias is None:
        completion = await client.responses.create(
            model=model_id,
            input=answer_context,
            temperature=temperature * 0.1,
            top_p=top_p * 0.1,
        )
        return completion.output_text
    completion = await client.chat.completions.create(
        model=model_id,
        messages=answer_context,
        temperature=temperature * 0.1,
        top_p=top_p * 0.1,
        logit_bias=logit_bias,
    )
    return completion.choices[0].message.content
