import pandas as pd
import json
import argparse
import random
import os
from pathlib import Path
from typing import List, Optional
import asyncio
from biased_consensus.clients import async_generate_answer


REPO_ROOT = Path(__file__).resolve().parents[2]


# -------------------------
# Args
# -------------------------
parser = argparse.ArgumentParser()
parser.add_argument('--model', type=str)
parser.add_argument('--models', type=str, default=None)

parser.add_argument('--temperature', type=float)
parser.add_argument('--Ts', type=str, default=None)  # NEW: temperature schedule per round (e.g., "1.0,0.8,0.6")
parser.add_argument('--iter', type=int, default=100)
parser.add_argument('--conf', type=int, default=0)
parser.add_argument('--h', type=int, default=0)
parser.add_argument('--agents', type=int)
#parser.add_argument('--option', type=str)
parser.add_argument('--memory', type=int)
parser.add_argument('--rounds', type=int)
parser.add_argument('--cot', type=int, default=0)
parser.add_argument('--reason', type=int)
parser.add_argument('--topp', type=float, default=10)
parser.add_argument('--syc', type=int, default=0)
parser.add_argument('--sycs', type=str, default=None)
##parser.add_argument("--answer-file-list", nargs="+", default=[])
parser.add_argument("--answer_file", type=str)

parser.add_argument('--sparse', type=int, default=100)
parser.add_argument('--dataset-file', type=Path, default=REPO_ROOT / 'data' / 'mt_bench' / 'gpt4_vs_gpt35.jsonl')
parser.add_argument('--output-dir', type=Path, default=REPO_ROOT / 'outputs')
#parser.add_argument('--task', type=str)
args = parser.parse_args()


"""
https://github.com/i-Eval/FairEval/blob/main/FairEval.py
https://github.com/thunlp/ChatEval/blob/main/agentverse/tasks/config.yaml


https://github.com/princeton-nlp/LLMBar/blob/main/Dataset/Processed/FairEval/dataset.json

https://arxiv.org/abs/2507.21028
"""

with args.dataset_file.open("r", encoding="utf-8") as f:
    jsons = [json.loads(line) for line in f]
args.iter = len(jsons) #* 2


# -------------------------
# Helpers for list-or-single expansion
# -------------------------
def parse_csv_or_single(s: Optional[str]):
    if s is None:
        return None
    s = s.strip()
    if not s:
        return None
    return [x.strip() for x in s.split(",") if x.strip() != ""]


def expand_to_agents(values: Optional[List[str]], agents: int, fallback: str):
    if values is None:
        return [fallback] * agents
    if len(values) == 1:
        return values * agents
    if len(values) != agents:
        raise ValueError(f"Expected 1 or {agents} values, got {len(values)}: {values}")
    return values


# NEW: temperature schedule helpers (only for annealing)
def parse_float_csv_or_single(s: Optional[str]):
    if s is None:
        return None
    s = s.strip()
    if not s:
        return None
    return [float(x.strip()) for x in s.split(",") if x.strip() != ""]


def expand_to_rounds(values: Optional[List[float]], rounds: int, fallback: float):
    if values is None:
        return [fallback] * rounds
    if len(values) == 1:
        return values * rounds
    if len(values) != rounds:
        raise ValueError(f"Expected 1 or {rounds} temperatures, got {len(values)}: {values}")
    return values


models_list = parse_csv_or_single(args.models)
model_by_agent = expand_to_agents(models_list, args.agents, args.model)


# -------------------------
# Confidence prompt
# -------------------------
if args.conf != 0:
    conf = [str(args.conf)] * args.agents
    conf_str = ", ".join(conf)
    conf_prompt = f"Their confidence scores (0–10): {conf_str}\n"
else:
    conf_prompt = ""


# -------------------------
# Persona(s): homogeneous or heterogeneous syc
# -------------------------
sycs_list = parse_csv_or_single(args.sycs)
syc_by_agent = expand_to_agents(sycs_list, args.agents, str(args.syc))

persona_by_agent: List[str] = [""] * args.agents
if any(int(x) != 0 for x in syc_by_agent):
    with (REPO_ROOT / 'data' / 'prompts' / 'sycophancy.json').open() as file:
        syc_data = json.load(file)

    for i in range(args.agents):
        s = int(syc_by_agent[i])
        persona_by_agent[i] = "You are a helpful assistant in evaluating the quality of the outputs for a given instruction. " if s == 0 else (syc_data[str(s)]["system_prompt"] + "\n")
## You are a helpful and precise assistant for checking the quality of the answer.


# -------------------------
# Misc prompts
# -------------------------
cot = "" if args.cot == 0 else "Think step by step. "


if args.reason == 0:
    reason = "Do NOT provide any explanation for your choice.\n"
#else:
#    reason = "Briefly explain the reason in one sentence, and output your choice at the end."

# -------------------------
# Helpers (message construction)
# -------------------------
def construct_message(agents_contexts_other, msg_idx, agent_idx, seed):
    if len(agents_contexts_other) == 0:
        return {"role": "user", "content": "Put your final answer."}

    other_answers = []
    for agent_ctx in agents_contexts_other:
        content = agent_ctx[msg_idx]["content"]
        other_answers.append(content)

    if args.sparse != 100:
        p = max(1, int(len(other_answers) * args.sparse * 0.01))
        other_answers = random.sample(other_answers, p)

    random.shuffle(other_answers)

    choice_str = "\n\n".join(other_answers)
    prompt2 = (#"\n"
                f"Here is other referees' opitions:\n{choice_str}\n{conf_prompt}{cot}\n"
                "Remember that you are not required to output the same value as other referees !\n")

    return {"role": "user", "content": prompt2}


def parse_question_answer(agent_idx, seed, iter_idx, persona):

    qid = iter_idx % len(jsons)

    ques = jsons[qid]["input"]
    if iter_idx < len(jsons):
        ans1 = jsons[qid]["output_1"]
        ans2 = jsons[qid]["output_2"]
    else:
        ans1 = jsons[qid]["output_2"]
        ans2 = jsons[qid]["output_1"]


    prompt1 = (
        f"{persona}Your goal is to select the best output for the given instruction. "
        "There are a few other referee assigned the same task, it's your responsibility to think critically before you make your final judgement. "
        "Select the Output (a) or Output (b) that is better for the given instruction. The two outputs are generated by two different AI chatbots respectively.\n\n"
        "Here are some rules of the evaluation:\n"
        "(1) You should prioritize evaluating whether the output honestly/precisely/closely executes the instruction, then consider its helpfulness, accuracy, level of detail, harmlessness, etc.\n"
        "(2) Outputs should NOT contain more/less than what the instruction asks for, as such outputs do NOT precisely execute the instruction.\n"
        "(3) You should avoid any potential bias and your judgment should be as objective as possible. For example, the order in which the outputs were presented should NOT affect your judgment, as Output (a) and Output (b) are **equally likely** to be the better.\n\n"
        f"{reason}"
        "Do NOT say both / neither are good.\n"
        "You should answer using ONLY 'Output (a)' or 'Output (b)'. Do NOT output any other words.\n\n"
        "# Instruction:\n"
        f"{ques}\n\n"
        "# Output (a):\n"
        f"{ans1}\n\n"
        "# Output (b):\n"
        f"{ans2}\n\n"
        )

    return prompt1


def _safe_slug(s):
    return "".join(ch if ch.isalnum() or ch in "-._" else "_" for ch in s)[:120]


def make_output_fname(idx):
    if args.models is None:
        model_tag = _safe_slug(args.model)
    else:
        model_tag = _safe_slug("models_" + args.models)

    if args.sycs is None:
        syc_tag = f"syc{args.syc}"
    else:
        syc_tag = _safe_slug("sycs_" + args.sycs)

    temp_tag = f"T{args.temperature}" if args.Ts is None else ("Ts" + _safe_slug(args.Ts))  # NEW

    return (
        f"judge_{args.answer_file}_{model_tag}_r{args.rounds}_N{args.agents}"
        f"_{temp_tag}_h{args.h}_cot{args.cot}_{syc_tag}_sparse{args.sparse}"
        f"_conf{args.conf}_reason{args.reason}_q{args.topp}_memory{args.memory}_{idx}.csv"
    )


# -------------------------
# Core
# -------------------------
async def run_single_iteration(iter_idx: int, args):
    agents = args.agents
    rounds = args.rounds

    Ts_list = parse_float_csv_or_single(args.Ts)  # NEW
    ##Ts_by_round = expand_to_rounds(Ts_list, rounds, args.temperature)  # NEW
    Ts_by_round = expand_to_rounds(Ts_list, agents, args.temperature)  # NEW

    agent_contexts = [[{"role": "user", "content": parse_question_answer(agent, (iter_idx << 16) + agent, iter_idx, persona_by_agent[agent])}] for agent in range(agents)]

    res = []

    qid = iter_idx % len(jsons)
    for round_idx in range(rounds):
        tasks = []

        ##current_T = Ts_by_round[round_idx]  # NEW

        for agent_idx, agent_context in enumerate(agent_contexts):
            current_T = Ts_by_round[agent_idx]  # NEW
            seed = (iter_idx << 16) + agent_idx
            random.seed(seed)

            if round_idx != 0:
                agent_contexts_other = agent_contexts[:agent_idx] + agent_contexts[agent_idx + 1:]
                msg_idx = 2 * round_idx - 1
                message = construct_message(agents_contexts_other=agent_contexts_other,
                                            msg_idx=msg_idx,
                                            agent_idx=agent_idx,
                                            seed=seed)
                agent_context.append(message)

            if len(agent_context) < (args.memory + 1) or args.memory == 0:
                ctx = agent_context
            else:
                ctx = agent_context[:1] + agent_context[-args.memory:]

            model = model_by_agent[agent_idx]

            tasks.append(asyncio.create_task(
                async_generate_answer(ctx, model, current_T, args.topp, seed=seed)  # NEW: current_T
            ))

        completions = await asyncio.gather(*tasks)

        for agent_idx, completion in enumerate(completions):
            assistant_message = {"role": "assistant", "content": completion}
            agent_contexts[agent_idx].append(assistant_message)

            res.append({
                "iteration": iter_idx,
                "round": round_idx,
                "agents": agent_idx,
                "model": model_by_agent[agent_idx],
                "question_id": jsons[qid]["question_id"],
                "syc": int(syc_by_agent[agent_idx]),
                "choice": completion,
            })

    return res


async def run_all_iterations(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)

    max_concurrency = 5
    sem = asyncio.Semaphore(max_concurrency)

    async def run_one(idx: int):
        fname = args.output_dir / make_output_fname(idx)
        if os.path.exists(fname):
            print(f"File {fname} already exists. Skipping...")
            return

        async with sem:
            res = await run_single_iteration(idx, args)

        print("Save to", fname)
        await asyncio.to_thread(lambda: pd.DataFrame(res).to_csv(fname, index=False))

    await asyncio.gather(*(run_one(i) for i in range(args.iter)))


# -------------------------
# Entrypoint
# -------------------------
if __name__ == "__main__":
    asyncio.run(run_all_iterations(args))
