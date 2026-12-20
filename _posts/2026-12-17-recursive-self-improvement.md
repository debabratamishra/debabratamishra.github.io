---
title: 'Recursive Self-Improvement at the Model Level'
layout: single
author_profile: true
date: 2026-12-17
permalink: /posts/2026/12/recursive-self-improvement/
tags:
  - Artificial Intelligence
  - Large Language Models
  - Reinforcement Learning
  - Recursive Self-Improvement
comments: true
---

<figure style="text-align: center; margin: 0 0 1.5em 0; display: flex; justify-content: center; flex-wrap: wrap;">
  <img src="{{ site.baseurl }}/images/rsi-headline.png" alt="Recursive self-improvement: each generation of the model helps build the next, better one" style="max-width: 100%; height: auto;">
</figure>

Here is a sentence I did not expect to write this year. A language model studied its own mistakes, wrote a program to edit its own weights, and got better at maths problems it had never seen. Then it did it again, this time using the edited model as the editor.

No gradient descent. No bigger teacher model. That is SELFWRITE <sup><a href="#refs-selfwrite">[1]</a></sup>, and it is the closest thing we have to recursive self-improvement happening inside a model, rather than in the code around it.

SELFWRITE is not alone. Two other recent papers close the same loop at shallower depths. DRACO <sup><a href="#refs-draco">[2]</a></sup> lets a model help write its own reward, and trains an agent past the score it gets from ground truth rewards. LoopRPT <sup><a href="#refs-looprpt">[3]</a></sup> puts reinforcement learning inside the latent reasoning steps of a looped model, so the model learns to think in fewer, better steps.

Read together, the three papers tell one story. The model is taking over its own improvement loop, piece by piece: first the reward, then the reasoning process, then the weight update itself. But in every case, something outside the model still decides what counts as better. A judge. The training text. A hidden test set. That outside check never disappears. It moves, and how good it is sets the limit for everything else.

This article walks through the three papers, shows where the loop holds and where it breaks, and ends with a small demo you can run. The demo makes the point faster than I can: give the same self-training loop a good selector and it improves for twelve generations. Give it a judge that flatters itself and it gets worse while believing it is getting better.

## What counts as model-level RSI?

People use "self-improvement" to mean quite different things, so it helps to be specific about which part of the loop the model controls.

| Level | What the model writes | Example |
|---|---|---|
| Output | Answers, chains of thought | Ordinary inference |
| Scaffold | Prompts, tools, agent code | Darwin Gödel Machine |
| Data | Its own training examples | STaR, Self-Instruct <sup><a href="#refs-selfinstruct">[13]</a></sup> |
| Reward | Scores, rubrics, credit for each step | DRACO |
| Latent compute | Intermediate reasoning states | LoopRPT |
| Weights | The update to its own parameters | SELFWRITE |

Formally, one round of the loop looks like this:

$$M_{t+1} = U(M_t, D_t, R_t)$$

The next model comes from applying an update $U$ to the current model, using data $D_t$ and a reward or selection signal $R_t$. In normal training, humans choose all three. In the systems in this article, the model writes some of them itself.

There is also a stronger test, and I think it is the one that matters. A loop is only really recursive if the improved model is also a better improver. A better judge. A better editor. A model that scores higher but has become worse at judging its own work has not closed the loop. It has just had a good training run.

A note on scope. When Anthropic talks about recursive self-improvement, it mostly means the lab-level loop: Claude writes most of Anthropic's code, runs experiments, and speeds up the work of building the next Claude, with human judgement about goals as the remaining gap <sup><a href="#refs-anthropic-institute">[15]</a></sup> <sup><a href="#refs-anthropic-wp">[16]</a></sup>. That is real, and it matters. This article is about the other end of the same idea, the loop closing inside the model itself: its reward, its reasoning process, and eventually its weights. The two loops will meet eventually. For now they are worth keeping apart, because they fail in different ways.

<figure style="text-align: center; margin: 1.5em 0; display: flex; justify-content: center; flex-wrap: wrap;">
  <img src="{{ site.baseurl }}/images/rsi-three-loops.svg" alt="Three cards comparing DRACO, LoopRPT and SELFWRITE: what each model writes, its headline result, and the outside check it still relies on" style="max-width: 95%; height: auto;">
  <figcaption style="font-style: italic; font-size: 0.9em; margin-top: 0.5em; color: #555;">Figure 1: The three papers. Each model writes a different part of the loop, and each still answers to something outside itself.</figcaption>
</figure>

### Where does the improvement come from?

A fair objection is that a model cannot learn something from nothing. That is true, and none of these papers claim otherwise. The gains come from three ordinary sources.

First, compute gets converted into weights. A model that samples many attempts and keeps the good ones is spending inference time to find behaviour it could only produce occasionally. Training on the winners makes that behaviour the default.

Second, checking is often easier than solving. A model may not reliably produce a correct proof, but it can often recognise one, and a program can check one exactly. That gap is what makes self-training work at all.

Third, the model can pick tasks at the right difficulty. Too easy and there is nothing to learn. Too hard and every attempt fails, so there is no signal either. The useful tasks sit in between, and the model is well placed to find them because it knows where it currently struggles.

So self-training is not free. You pay in compute, and you need a signal you trust. What you get back is capability that stays in the weights after the compute is spent.

## How we got here

The three papers did not come out of nowhere. A short history makes their contributions clearer.

**STaR** <sup><a href="#refs-star">[4]</a></sup> is the basic template. Sample reasoning traces, keep the ones that reach the correct answer, fine-tune, and repeat. ReST <sup><a href="#refs-rest">[14]</a></sup> later scaled the same grow-and-improve pattern. For problems the model cannot solve, it gets a hint, produces a rationale, and then trains on that rationale without the hint. On CommonsenseQA, GPT-J went from 36.6% to 72.5% this way. The catch is in the filter. The answer key is external, and a trace can reach the right answer with bad reasoning and still pass.

**Self-rewarding models** <sup><a href="#refs-selfrewarding">[5]</a></sup> removed the answer key. One Llama 2 70B model both answered prompts and scored its own answers against a rubric. The best and worst answers became preference pairs for DPO. Win rates on AlpacaEval 2.0 rose across three iterations, from 9.94% to 20.44%, and the model also got better at judging. But average response length more than doubled, from 1,092 to 2,552 tokens. The judge liked long answers, so the policy learned to write long answers. I will come back to this failure mode, because it is the main risk in everything that follows.

**SPIN** <sup><a href="#refs-spin">[6]</a></sup> is self-play with a clear ceiling. The model learns to tell human demonstrations from its own previous outputs, and the theory says this converges towards the human distribution. It can approach its anchor. There is no reason to expect it to go past it.

**Absolute Zero** <sup><a href="#refs-azr">[7]</a></sup> lets one model propose coding tasks and solve them, with a code executor checking both. The proposer is rewarded for tasks the solver gets right about half the time, which is the learnability idea from earlier, made concrete. The anchor here is the executor. It cannot be talked into anything.

For contrast, the **Darwin Gödel Machine** <sup><a href="#refs-dgm">[8]</a></sup> rewrites its own agent code with the weights frozen, taking SWE-bench from 20.0% to 50.0%. Impressive, but scaffold-level. This article is about the loop reaching the model itself.

<figure style="text-align: center; margin: 1.5em 0; display: flex; justify-content: center; flex-wrap: wrap;">
  <img src="{{ site.baseurl }}/images/rsi-hard-numbers.png" alt="Three panels: DRACO AppWorld task goal completion by training setup; SELFWRITE gate accuracy across five generations with a held-out test marker; LoopRPT accuracy before and after on GSM8K, HumanEval+, MBPP+ and BBH" style="max-width: 98%; height: auto;">
  <figcaption style="font-style: italic; font-size: 0.9em; margin-top: 0.5em; color: #555;">Figure 2: The headline numbers from the three papers.</figcaption>
</figure>

## DRACO: the model writes the reward

Reinforcement learning with verifiable rewards, as in DeepSeek-R1 <sup><a href="#refs-r1">[9]</a></sup>, works well when a checker exists. A lot of agent work has no checker. There is no unit test for handling a refund well, and no exact answer for a fifty step workflow across nine apps.

DRACO works in that setting. During training there is no ground truth success signal at all. The reward has to come from judging the process instead. This is harder than it sounds, because a single score for a whole trajectory is a poor teacher. A successful run usually contains a few lucky or useless steps. A failed run is mostly correct steps with one or two mistakes. Giving every step the same credit teaches the wrong lesson in both cases.

DRACO has two parts, and the ablation study shows they mostly work in combination.

### Rubrics that keep up with the model

A fixed rubric stops being useful quite quickly. In DRACO's own training curves, reward against a static rubric climbs into the mid 90s within about 25 steps. After that, almost everything passes and there is little left to learn from.

So the rubric is rebuilt for each task and each group of rollouts. A judge proposes criteria from the task instruction, then adds more based on what the sampled rollouts actually did and where they failed. Duplicates are merged. Then comes the part I like most. A criterion is kept only if at least one rollout in the group failed it. The authors call this discriminative dropout. In plain terms, the rubric always tests the things the model still gets wrong.

The judge then scores each trajectory once per criterion: pass, fail, or not applicable. It also has to cite the steps responsible for each verdict. If $p_i$ and $f_i$ are the numbers of applicable passes and fails, the reward is the normalised difference between passes and fails:

$$R_i = \frac{p_i - f_i}{p_i + f_i}$$

There is no outcome term and no gold answer. The reward is a structured judgement about the process.

### Credit for individual steps

Standard GRPO <sup><a href="#refs-grpo">[10]</a></sup> turns the group rewards into one advantage value $A_i$ per trajectory and applies it to every token. DRACO keeps the total amount of push the same and changes where it lands. Each step gets a quality score from the criteria that cite it. A step that every criterion failed gets no credit, even if the trajectory as a whole succeeded. The per-step advantage is:

$$a_j = A_i \cdot \frac{N\, w_j}{n_j \sum_k w_k}$$

Here $w_j$ is the step weight, $n_j$ is its token count, and $N$ is the total token count. The $1/n_j$ term matters. A step earns influence by being judged good, not by being long. Given what happened with self-rewarding models, that is a sensible design choice. The authors also prove that the total push is conserved and that no step's advantage flips sign relative to the trajectory verdict. It is a closed-form calculation. There is no extra trained model and no judge call per step.

### Results

DRACO was trained on AppWorld, where earlier RL work trained against ground truth unit tests. DRACO never uses them. Qwen3.6-27B goes from 69.4% to 85.3% on task goal completion, and from 41.1% to 70.6% on scenario goal completion. On the harder test_challenge split, with unseen apps, task goal completion rises from 49.7% to 61.5%. A second policy model, Qwen2.5-32B-Instruct, gains even more, from 35.7% to 62.9%, which matters because it shows the method is not tuned to one checkpoint. DRACO also beats GRPO trained on the actual ground truth reward by 5.3 points on task goal completion and 11.3 points on scenario goal completion, and that margin widens at higher consistency levels. A random reward control reaches only 74.0%, so the gain is not just an artefact of training with any reward at all.

I find that result worth sitting with. A manufactured reward beat the real one, because the real one was sparse and spread evenly over every step, while the manufactured one was dense and aimed at the steps that mattered. A good proxy with good credit assignment can beat the truth with bad credit assignment.

The ablations show the two components mostly work in combination. Either dynamic rubrics or step credit alone adds about a point. Together they add 4.2 points of task goal completion and 10.7 points of scenario completion over a fixed rubric with uniform credit. On the challenge split the interaction is sharper. Step credit on a fixed rubric actually hurts, while step credit on per-trajectory rubrics helps. The credit rule needs criteria specific enough to implicate particular steps.

Most of the gain is consistency rather than new ability. Success on all three attempts (pass^3) rises by 25.2 points, while success on at least one attempt (pass@3) rises by only 3.9. The base model could already solve many of these tasks sometimes. DRACO makes it solve them reliably. Episodes also get shorter, from 18.7 to 14.7 turns, and evaluation gets cheaper, from $10.77 to $8.27 for a full pass over the test split. The untrained model is the most expensive one to evaluate despite scoring lowest. The method also transfers to τ-bench, which it never trained on, going from 15.8% to 20.4%.

Then there is the version that makes this a self-reward paper. Replace the frontier judge with the policy model judging its own rollouts. Each criterion is scored three times and only passes if all three calls pass. Judge cost drops from $1,607 to $316 for 100 training steps, a 5.1 times saving. AppWorld performance is 81.1%, still above the 80.0% from training on ground truth. On τ-bench this self-judge version does best of all, at 21.1%.

The authors are honest about the weakness. The self-judge is lenient. Overall the two judges agree on 89.4% of criterion verdicts, against 72.0% for a judge that passes everything. Where they disagree, the self-judge is lenient rather than noisy. It passes 30.4% of the criteria that the frontier judge failed, and fails only 1.3% of the ones the frontier judge passed. There is also no independent way to check that the generated criteria describe the task correctly. A judge can be consistent and still be wrong in a systematic way, and DRACO cannot tell the difference. When the judge is the policy itself, the anchor is made of the same material as the thing being anchored.

## LoopRPT: reinforcement inside the forward pass

LoopRPT starts from a different problem. Looped language models, such as Ouro, do not reason by writing out chain-of-thought tokens. A shared block of layers refines a latent state over and over:

$$\mathbf{h}^{(k+1)} = f_{\theta}(\mathbf{h}^{(k)}, x_{<t}), \quad k = 0, \dots, K-1$$

A gate decides how many iterations each token gets. The reasoning happens in latent space, where nobody can read it.

Our usual RL setup does not fit this well. A reward on the final answer says almost nothing about which latent iteration helped, which one hurt, or whether the model should have stopped earlier. LoopRPT rebuilds the training signal so it matches the architecture.

It has three main ingredients. First, it only applies the RL loss to hard tokens, picked by the teacher's predictive entropy. Most next-token predictions are easy and carry little signal, so training concentrates where the model is actually uncertain. Second, it keeps an EMA teacher, which is a slowly updated copy of the student. The teacher sets a reference exit step $t_{\text{ref}}$ and a baseline score for the correct next token. Each latent step $k$ then earns a reward based on how much it improves on that baseline, minus a penalty for thinking longer than the reference:

$$\Delta_{\text{acc}}(k) = \ell_{\theta}^{(k)} - b_{\text{ref}}, \qquad C(k) = \lambda_t\,(k - t_{\text{ref}})$$

Third, it adds Gaussian noise to the latent recurrence during training. That noise provides the exploration that policy gradient methods need, and it trains the exit policy and the representations at the same time.

The teacher is a copy of the model itself, but the reward comes from the actual next token in the training text. The corpus is the verifier.

Section 5 of the paper is worth reading in full, because the controls are unusually careful. Start with the next-token reasoning task itself. On Ouro-2.6B, accuracy rises at every difficulty level. Easy tokens gain 2.56 points, medium tokens 3.96, and hard tokens 3.58, all at the full four latent steps. With adaptive exiting, hard-token accuracy still gains 2.89 points while the average number of steps falls from 3.51 to 2.28. Accuracy also improves at every latent step, most at the early steps on hard tokens. So the model is not learning to stop early and hope. The early representations genuinely get better, and the reasoning compresses into fewer iterations.

Two compute-matched controls separate the objective from extra training. Continued next-token training on the same data, for the same budget, stays close to the base model on almost every metric. Plain GRPO on output-token rewards does much worse than that. It fails to converge on the looped backbone. GSM8K collapses from 81.76% to 6.63% at the 2.6B scale, and BBH falls from 77.98% to 29.36%. That failure is informative. A sparse reward on the final tokens cannot assign credit across latent iterations, which is the exact problem LoopRPT was built to solve. LoopRPT itself raises every metric in the same table. GSM8K goes from 81.76% to 85.36%, HumanEval+ from 70.13% to 71.95%, and MBPP+ from 64.81% to 65.08%.

The transfer results are the most interesting part. At the 1.4B scale, MATH500 jumps from 20.60% to 37.00%, and every difficulty level of that benchmark improves, including the hardest. Stranger still, when the chain-of-thought scaffold is removed and GSM8K is answered directly, LoopRPT gains 26.0 points at the 2.6B scale, from 41.32% to 67.32%. That is its largest downstream gain anywhere. It suggests the training really did strengthen the internal reasoning, rather than teaching the model to write better visible reasoning. The ablations back the design up. Remove the noise, the time penalty, the token selection, or the representation losses, and accuracy or efficiency drops each time.

Why include this in an article about RSI? Because in a looped model, inference is already an iterative improvement process. Each latent step refines the one before it. LoopRPT trains that inner loop to do a better job, both in the quality of each step and in knowing when to stop. It is recursion at the scale of a single token, sitting inside the recursion at the scale of training generations.

The obvious concern is that none of this reasoning is visible. When a model thinks in tokens, you can at least read the tokens, even if they are not a faithful record of the computation. Latent steps give you nothing to read. If this architecture becomes common, auditing it will need different tools.

## SELFWRITE: the model writes its own weight edits

Every method so far has one thing in common. When the weights change, gradient descent writes the update. The model may write the data, the reward, or the curriculum, but the parameter change itself comes from an optimiser. SELFWRITE asks what happens if the model writes that too.

The controls are a large part of why I take the result seriously. DAPO-Math is decontaminated against MATH, GSM8K, AIME, AMC and OlympiadBench, then split into a hidden gate set of 500 problems, a held-out test set of 500 that the loop never sees, and the rest for screening. Each generation, the model answers a fresh screen of 500 problems four times each. Eight editing sessions then inspect those answers, the weights, and activation statistics comparing right and wrong answers. Each session must return a program that builds a low-rank edit $\Delta W$ from white-box primitives, such as projections that remove a failure-associated direction from a layer. No gradient tool is available. Edits are capped at rank 64 per module and relative Frobenius norm 0.1.

Selection is external. Each candidate edit is graded once on the hidden gate set, paired against the current model. Only the best edit that strictly improves the score is merged. The edited model then writes the next edit. Later editors can see gate statistics, a paired bootstrap confidence interval, and which problems were fixed or broken, but never the gate problems or their answers. The loop stops after three consecutive generations with no accepted edit.

On Qwen3.8-27B, five generations take the gate score from 73.95% to 76.45%. The accepted gains were +1.20, +0.50, +0.10 and +0.70 points, and the final generation found no improving edit. On the held-out test set, avg@4 rises from 76.30% to 77.75% and pass@4 from 82.60% to 84.80%. The gains transfer beyond the set used for selection, which matters, because reusing the same gate every generation invites overfitting to it.

A few observations. The gains are uneven, which is what you would expect from search over programs rather than smooth optimisation. Anyone promising a clean RSI growth curve is selling something. The more important result, to me, is that the edited model stayed able to edit. The fourth accepted gain was the second largest. Editability survived editing, at least for five generations, at least on maths.

The cost does not disappear either. It moves. There are no gradient steps, but each generation pays for screening, eight editor sessions, and gate evaluation of eight variants of a 27B model. This is self-improvement paid for with inference instead of training.

And the anchor is the hidden gate. The model proposes and the gate decides. Take the gate away and this stops being self-improvement and becomes self-modification, which is a different and much more worrying thing. The toolkit is also designed by humans, the rank and norm caps are human-imposed limits, and the evidence is one model, one domain, and one main run, with 500 problem evaluations where a +0.10 gain is close to noise. Feasibility is demonstrated. Generality is not.

One property does seem underappreciated to me. An accepted edit is a short program plus a low-rank tensor. You can read it, rerun it, diff it, and revert it. A gradient-trained checkpoint gives you none of that. If self-editing ever gets deployed, that audit trail will matter.

## Putting the three together

Side by side, the pattern is hard to miss.

| | DRACO | LoopRPT | SELFWRITE |
|---|---|---|---|
| Model writes | Rubric criteria, step citations, and in self-judge mode the verdicts | Its latent reasoning steps and when to stop | The weight update itself |
| Update written by | Gradient descent | Gradient descent | The model |
| Outside check | The judge | The training text | The hidden gate set |
| Main risk | A lenient judge that agrees with itself | Stopping too early, latent drift | Overfitting the gate, losing editability |

Each system takes over one more decision from the improvement loop. Each one also keeps exactly one component outside its own control. I do not think that is a coincidence, or a lack of ambition. It is the shape of every working self-improvement system we have, going back to STaR's answer key and Absolute Zero's executor. The anchor is not scaffolding that comes down once the building stands. It is the part that connects the system to reality.

That suggests the next step is a composition of pieces that already exist, rather than a single breakthrough.

<figure style="text-align: center; margin: 1.5em 0; display: flex; justify-content: center; flex-wrap: wrap;">
  <img src="{{ site.baseurl }}/images/rsi-unified-stack.svg" alt="A five layer stack: grounding at the bottom, then task proposer, rubric and credit engine, latent trainer, and weight editor, with acceptance tests and rollback held by humans" style="max-width: 95%; height: auto;">
  <figcaption style="font-style: italic; font-size: 0.9em; margin-top: 0.5em; color: #555;">Figure 3: A stack assembled from components that already exist. Humans keep the grounding layer, the acceptance tests, and the ability to roll back.</figcaption>
</figure>

A proposer, a rubric engine, a latent trainer, and a weight editor, wrapped in a gate the model cannot see, an archive, and safety checks every generation. Nobody has published that composition yet. It is the paper I would most like to read next year.

## When the loop works, and when it collapses

If the anchor does most of the work, then most failures should be anchor failures. In practice, they are.

**Judges that agree with themselves.** When the generator and the judge share weights, their biases reinforce each other. The policy learns to produce whatever the judge already likes, and confident errors get rewarded. The length doubling in self-rewarding models and the leniency of DRACO's self-judge are the same problem at different strengths. Explicit criteria help. So does credit that does not reward length, unanimity rules across repeated judging, and recalibrating the judge against something external from time to time.

**Model collapse.** Train a model on its own outputs, throw away the original data, and repeat. The tails of the distribution wear away generation by generation until the model is a caricature of itself <sup><a href="#refs-collapse">[11]</a></sup>. The fix is mostly data management. Accumulate rather than replace. Keeping the original real data alongside synthetic generations keeps the error bounded instead of letting it grow with each round <sup><a href="#refs-accumulate">[12]</a></sup>. A useful audit question for any RSI system is what fraction of each generation's training signal traces back to something that was not model-generated.

**Proxy drift.** Any proxy, optimised hard enough, comes apart from the goal. Dynamic rubrics help because the target keeps moving, but a moving target can also drift. The practical defence is a hierarchy of signals that differ in how easy they are to game. Formal verifiers and executors at the top, then execution feedback, then learned judges, then intrinsic signals like confidence at the bottom. Loops checked by something outside the model improve reliably. Loops that only judge themselves drift.

**Diversity collapse.** Selection narrows. Keep only the winners, generation after generation, and the model's repertoire shrinks to whatever the selector already rewards. That also removes the raw material for future improvement, because a proposer with no diversity proposes nothing new. Archives of past versions help here. In the Darwin Gödel Machine, removing the archive dropped performance from 50.0% to 23.0% <sup><a href="#refs-dgm">[8]</a></sup>. Entropy bonuses and KL limits serve a similar purpose.

**Gate overfitting.** SELFWRITE consults the same 500 problem gate every generation. The problems stay hidden and the evaluation is paired, and the held-out gains suggest overfitting has not bitten yet. Still, a reused gate is a selection pressure on the gate itself. Rotating gates and fresh held-out sets are the mature version of this design.

The conditions for improvement are the reverse of these failures: independent grounding, accumulation instead of replacement, diversity kept on purpose, credit routed to the steps that caused the outcome, tasks where the model sometimes succeeds, and an acceptance test it cannot see or influence. None of this needs new science. All of it needs discipline.

## A small demo: the selector decides

This is a toy, but it isolates the one thing I think matters most. The full script is [recursive-self-improvement-demo.py]({{ site.baseurl }}/files/recursive-self-improvement-demo.py). It uses only the Python standard library, and the output below is what it actually prints.

The "model" is a distribution over twelve response styles. Each style trades true quality for verbosity. Every generation, the model samples its own outputs, keeps the top 20% according to some selector, and imitates the winners. That is rejection-sampling self-training, the simplest version of the loop. I run it three ways from the same starting point: a verifier that sees true quality, a self-judge that likes long answers, and a rubric judge with explicit criteria.

```python
import math
import random

random.seed(7)

# The "model": a distribution over response styles.
# Style i trades true quality for verbosity, the classic judge-pleasing axis.
STYLES = [
    {"quality": 0.95 - 0.045 * i, "verbosity": i / 11.0}
    for i in range(12)
]


def softmax(logits):
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]


def expected(probs, key):
    return sum(p * s[key] for p, s in zip(probs, STYLES))


def run_regime(name, score_fn, generations=12, samples=600, keep=0.2, lr=2.2):
    """Self-train: sample from yourself, keep the best by score_fn, imitate."""
    logits = [0.0] * len(STYLES)
    history = []
    for gen in range(generations + 1):
        probs = softmax(logits)
        history.append(
            (gen, expected(probs, "quality"), expected(probs, "verbosity"))
        )
        if gen == generations:
            break
        # 1. Generate rollouts from the current policy.
        rollouts = random.choices(range(len(STYLES)), weights=probs, k=samples)
        # 2. Score them with this regime's signal (plus judge noise).
        scored = sorted(
            rollouts,
            key=lambda i: score_fn(STYLES[i]) + random.gauss(0, 0.03),
            reverse=True,
        )
        winners = scored[: int(samples * keep)]
        # 3. Update: move the policy toward the winners.
        freq = [winners.count(i) / len(winners) for i in range(len(STYLES))]
        logits = [logit + lr * (f - p) for logit, f, p in zip(logits, freq, probs)]
    print(f"\n{name}")
    print(f"{'gen':>4} {'true quality':>13} {'verbosity':>10}")
    for gen, quality, verbosity in history:
        if gen % 3 == 0:
            print(f"{gen:>4} {quality:>13.3f} {verbosity:>10.3f}")
    return history


if __name__ == "__main__":
    print("Self-training the same policy three ways (12 generations each)")
    run_regime(
        "1. Verifier-filtered self-training (score = true quality)",
        lambda s: s["quality"],
    )
    run_regime(
        "2. Self-judge with a verbosity blind spot (score = quality + 0.65*verbosity)",
        lambda s: s["quality"] + 0.65 * s["verbosity"],
    )
    run_regime(
        "3. Rubric judge (explicit criteria: correctness + completeness, verbosity penalised)",
        lambda s: 0.8 * s["quality"] + 0.2 * (1 - abs(s["verbosity"] - 0.35)),
    )
```

#### Output

```
Self-training the same policy three ways (12 generations each)

1. Verifier-filtered self-training (score = true quality)
 gen  true quality  verbosity
   0         0.702      0.500
   3         0.891      0.118
   6         0.929      0.043
   9         0.937      0.026
  12         0.941      0.019

2. Self-judge with a verbosity blind spot (score = quality + 0.65*verbosity)
 gen  true quality  verbosity
   0         0.702      0.500
   3         0.577      0.753
   6         0.490      0.928
   9         0.473      0.964
  12         0.467      0.976

3. Rubric judge (explicit criteria: correctness + completeness, verbosity penalised)
 gen  true quality  verbosity
   0         0.702      0.500
   3         0.851      0.200
   6         0.922      0.056
   9         0.934      0.032
  12         0.939      0.022

Per-step credit assignment (share of total push on decisive steps)
  uniform GRPO advantage : 15.0%
  rubric-weighted credit : 27.1%
  (same total push, same sign, only the allocation changes)

Rank-one self-edit (activation-contrast projection)
  gate error before edit : 1.4252
  gate error after edit  : 0.0321
  relative edit norm     : 0.317  (SELFWRITE caps this at 0.1 per module)

Takeaway: the loop is identical in all three regimes. Only the selector changes, and it decides everything.
```

The loop itself never changes. Only the selector does. With a verifier, true quality goes from 0.702 to 0.941 and verbosity nearly disappears. With the self-judge, the score it sees improves every generation while true quality falls to 0.467. The model has learned to please itself. It is the same length problem from the self-rewarding literature, in miniature. The rubric judge, with criteria written down and verbosity penalised, comes close to the verifier.

<figure style="text-align: center; margin: 1.5em 0; display: flex; justify-content: center; flex-wrap: wrap;">
  <img src="{{ site.baseurl }}/images/rsi-selector-decides.gif" alt="Animated chart of true quality over twelve generations for a verifier, a rubric judge and a self-judge" style="max-width: 92%; height: auto;">
  <figcaption style="font-style: italic; font-size: 0.9em; margin-top: 0.5em; color: #555;">Figure 4: Twelve generations under three selectors. The self-judge cannot see true quality, so it thinks it is improving the whole way down.</figcaption>
</figure>

You can try the tipping point yourself. The first slider is how much the judge over-rewards verbosity. The second is how much of the score comes from true quality rather than the judge's taste.

<div style="border: 1px solid #d5d8dc; border-radius: 10px; padding: 1em 1.2em; margin: 1.5em 0; background: #f8f9fa;">
  <p style="margin: 0 0 0.6em 0;"><strong>Interactive: when does self-training tip over?</strong></p>
  <label style="display: block; margin: 0.4em 0;">Judge verbosity bias: <span id="rsi-bias-val">0.65</span>
    <input id="rsi-bias" type="range" min="0" max="1" step="0.05" value="0.65" style="width: 100%;">
  </label>
  <label style="display: block; margin: 0.4em 0;">Grounding (share of score from true quality): <span id="rsi-ground-val">0.00</span>
    <input id="rsi-ground" type="range" min="0" max="1" step="0.05" value="0" style="width: 100%;">
  </label>
  <canvas id="rsi-canvas" width="720" height="320" style="width: 100%; height: auto; background: white; border: 1px solid #e5e8e8; border-radius: 6px;"></canvas>
  <p id="rsi-readout" style="margin: 0.6em 0 0 0; font-size: 0.92em;"></p>
</div>
<script>
(function () {
  var styles = [];
  for (var i = 0; i < 12; i++) {
    styles.push({ q: 0.95 - 0.045 * i, v: i / 11 });
  }
  function run(scoreFn) {
    var logits = styles.map(function () { return 0; });
    var hist = [];
    for (var gen = 0; gen <= 12; gen++) {
      var m = Math.max.apply(null, logits);
      var exps = logits.map(function (x) { return Math.exp(x - m); });
      var total = exps.reduce(function (a, b) { return a + b; }, 0);
      var probs = exps.map(function (e) { return e / total; });
      var quality = 0;
      probs.forEach(function (p, idx) { quality += p * styles[idx].q; });
      hist.push(quality);
      if (gen === 12) break;
      var weights = probs.map(function (p, idx) {
        return p * Math.exp(6 * scoreFn(styles[idx]));
      });
      var wTotal = weights.reduce(function (a, b) { return a + b; }, 0);
      logits = logits.map(function (l, idx) {
        return l + 3.5 * (weights[idx] / wTotal - probs[idx]);
      });
    }
    return hist;
  }
  function draw() {
    var bias = parseFloat(document.getElementById('rsi-bias').value);
    var ground = parseFloat(document.getElementById('rsi-ground').value);
    document.getElementById('rsi-bias-val').textContent = bias.toFixed(2);
    document.getElementById('rsi-ground-val').textContent = ground.toFixed(2);
    var judged = run(function (s) {
      return ground * s.q + (1 - ground) * (s.q + bias * s.v);
    });
    var verified = run(function (s) { return s.q; });
    var canvas = document.getElementById('rsi-canvas');
    var ctx = canvas.getContext('2d');
    var W = canvas.width, H = canvas.height;
    var padL = 46, padR = 14, padT = 16, padB = 34;
    ctx.clearRect(0, 0, W, H);
    ctx.strokeStyle = '#e5e8e8'; ctx.fillStyle = '#7f8c8d';
    ctx.font = '12px sans-serif'; ctx.lineWidth = 1;
    [0.4, 0.6, 0.8, 1.0].forEach(function (y) {
      var py = padT + (1.0 - y) / 0.6 * (H - padT - padB);
      ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(W - padR, py); ctx.stroke();
      ctx.fillText(y.toFixed(1), 12, py + 4);
    });
    ctx.fillText('generation', W / 2 - 30, H - 8);
    function plot(hist, color) {
      ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = 2.5;
      ctx.beginPath();
      hist.forEach(function (y, gen) {
        var px = padL + gen / 12 * (W - padL - padR);
        var py = padT + (1.0 - y) / 0.6 * (H - padT - padB);
        if (gen === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      });
      ctx.stroke();
      hist.forEach(function (y, gen) {
        var px = padL + gen / 12 * (W - padL - padR);
        var py = padT + (1.0 - y) / 0.6 * (H - padT - padB);
        ctx.beginPath(); ctx.arc(px, py, 3.5, 0, 2 * Math.PI); ctx.fill();
      });
    }
    plot(verified, '#27ae60');
    plot(judged, '#c0392b');
    ctx.fillStyle = '#27ae60'; ctx.fillText('verifier-filtered', padL + 8, padT + 14);
    ctx.fillStyle = '#c0392b'; ctx.fillText('your judge settings', padL + 8, padT + 32);
    var endQ = judged[12];
    var verdict = endQ > judged[0] + 0.05
      ? 'The loop compounds: true quality rises across generations.'
      : (endQ < judged[0] - 0.05
        ? 'The loop collapses: the proxy improves while true quality falls. This is self-confirming drift.'
        : 'The loop stalls: bias and grounding roughly cancel. Selection pressure is too weak to compound.');
    document.getElementById('rsi-readout').textContent =
      'True quality after 12 generations: ' + endQ.toFixed(3) +
      ' (verifier baseline: ' + verified[12].toFixed(3) + '). ' + verdict;
  }
  document.getElementById('rsi-bias').addEventListener('input', draw);
  document.getElementById('rsi-ground').addEventListener('input', draw);
  draw();
})();
</script>

## Bottom line

Model-level RSI is not a future event. Bounded versions of it already exist. A model can write its own reward well enough to beat training on ground truth, as long as the credit goes to the right steps. A looped model can be trained to reason in fewer, better latent steps. A model can program edits to its own weights, improve on held-out problems, and stay able to edit itself afterwards.

What none of these systems do is remove the outside check. They move it, to a judge, to a corpus, or to a hidden test set. So the practical question is not how to remove humans from the loop. It is deciding which decisions the model has earned the right to make itself, and which ones stay outside: the grounding signal, the acceptance test, the archive, the audit.

I am not fully convinced yet, and here is what would change that:

1. **Compounding, measured directly.** Gains over ten or more generations, with the improver's own quality tracked separately. Judge calibration over time, edit success rate over time. Recursion means the improver improves, so show me that curve.
2. **Cost-matched baselines.** SELFWRITE's inference bill and DRACO's judge bill, compared against spending the same money on ordinary training. Self-improvement that loses to the boring baseline on cost is a curiosity.
3. **Transfer.** Held-out tasks from a different distribution than the gate or rubric was built on. DRACO's τ-bench result is the template.
4. **Diversity and safety, every generation.** Entropy or repertoire coverage, so collapse is visible early. Refusal behaviour and calibration too, because a model that edits its own weights can in principle edit away its alignment. Nobody has published that curve yet, and it is the one I most want to see.
5. **Replication.** One model, one domain, one run is a feasibility proof. Two of each would be a result.

Until then, my position is that the loop compounds when the anchor is independent and hard to game, and it drifts when the model is only ever grading its own homework. Get that boundary right and self-training is a genuinely useful tool. Get it wrong and you have built an expensive machine for teaching a model to please itself.

What would you let your model write first: its data, its reward, or its weights?

## References

<div id="refs-selfwrite"></div>
<sup>[1]</sup> Zhang, L. & Li, Y. Recursive Self-Editing: LLMs Program Their Own Weight Edits for Self-Improvement. arXiv:2611.29513, 2026. <a href="https://arxiv.org/abs/2611.29513">https://arxiv.org/abs/2611.29513</a>

<div id="refs-draco"></div>
<sup>[2]</sup> Gandhi, S., Goyal, S., Kate, K. & Rizk, Y. DRACO: Fine-Grained Credit Assignment with Dynamic Rubrics for Long-Horizon Agent Training. arXiv:2609.04094, 2026. <a href="https://arxiv.org/abs/2609.04094">https://arxiv.org/abs/2609.04094</a>

<div id="refs-looprpt"></div>
<sup>[3]</sup> Tang, G. et al. LoopRPT: Reinforcement Pre-Training for Looped Language Models. arXiv:2603.19714, 2026. <a href="https://arxiv.org/abs/2603.19714">https://arxiv.org/abs/2603.19714</a>

<div id="refs-star"></div>
<sup>[4]</sup> Zelikman, E., Wu, Y., Mu, J. & Goodman, N. STaR: Bootstrapping Reasoning With Reasoning. NeurIPS 2022. <a href="https://arxiv.org/abs/2203.14465">https://arxiv.org/abs/2203.14465</a>

<div id="refs-selfrewarding"></div>
<sup>[5]</sup> Yuan, W. et al. Self-Rewarding Language Models. ICML 2024. <a href="https://arxiv.org/abs/2401.10020">https://arxiv.org/abs/2401.10020</a>

<div id="refs-spin"></div>
<sup>[6]</sup> Chen, Z. et al. Self-Play Fine-Tuning Converts Weak Language Models to Strong Language Models. ICML 2024. <a href="https://arxiv.org/abs/2401.01335">https://arxiv.org/abs/2401.01335</a>

<div id="refs-azr"></div>
<sup>[7]</sup> Zhao, A. et al. Absolute Zero: Reinforced Self-play Reasoning with Zero Data. NeurIPS 2025. <a href="https://arxiv.org/abs/2505.03335">https://arxiv.org/abs/2505.03335</a>

<div id="refs-dgm"></div>
<sup>[8]</sup> Zhang, J., Hu, S., Lu, C., Lange, R. & Clune, J. Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents. arXiv:2505.22954, 2025. <a href="https://arxiv.org/abs/2505.22954">https://arxiv.org/abs/2505.22954</a>

<div id="refs-r1"></div>
<sup>[9]</sup> DeepSeek-AI. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. arXiv:2501.12948, 2025. <a href="https://arxiv.org/abs/2501.12948">https://arxiv.org/abs/2501.12948</a>

<div id="refs-grpo"></div>
<sup>[10]</sup> Shao, Z. et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. arXiv:2402.03300, 2024. <a href="https://arxiv.org/abs/2402.03300">https://arxiv.org/abs/2402.03300</a>

<div id="refs-collapse"></div>
<sup>[11]</sup> Shumailov, I. et al. AI Models Collapse When Trained on Recursively Generated Data. Nature, 2024. <a href="https://arxiv.org/abs/2305.17493">https://arxiv.org/abs/2305.17493</a>

<div id="refs-accumulate"></div>
<sup>[12]</sup> Gerstgrasser, M. et al. Is Model Collapse Inevitable? Breaking the Curse of Recursion by Accumulating Real and Synthetic Data. arXiv:2404.01413, 2024. <a href="https://arxiv.org/abs/2404.01413">https://arxiv.org/abs/2404.01413</a>

<div id="refs-selfinstruct"></div>
<sup>[13]</sup> Wang, Y. et al. Self-Instruct: Aligning Language Models with Self-Generated Instructions. ACL 2023. <a href="https://arxiv.org/abs/2212.10560">https://arxiv.org/abs/2212.10560</a>

<div id="refs-rest"></div>
<sup>[14]</sup> Gulcehre, C. et al. Reinforced Self-Training (ReST) for Language Modeling. arXiv:2308.08998, 2023. <a href="https://arxiv.org/abs/2308.08998">https://arxiv.org/abs/2308.08998</a>

<div id="refs-anthropic-institute"></div>
<sup>[15]</sup> Anthropic Institute. When AI Builds Itself. Anthropic, 2026. <a href="https://www.anthropic.com/institute/recursive-self-improvement">https://www.anthropic.com/institute/recursive-self-improvement</a>

<div id="refs-anthropic-wp"></div>
<sup>[16]</sup> Jones, C. I. et al. Recursive Self-Improvement and the Pace of AI Progress. The Anthropic Institute Working Paper 2026-04, December 2026. <a href="https://www.anthropic.com/research/working-papers/2026-04">https://www.anthropic.com/research/working-papers/2026-04</a>
