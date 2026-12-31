# Toddler school: Python as physics, an LLM as playmate, the core as the world

Status: idea from a chat, 2026-12-21. Never run as a loop. Its rule (reward trains the mouth, never the core) is in force. The first "toddler"
tests used fixed question-answer cards: [matrix solves](../notes/results/08-1-solved-toddler.md) and
[a trained core](../notes/results/tiny-core.md), both 2026-12-23. Continues `04-inner-world.md`.

**Idea (owner).** Treat the model as a toddler. Feed it things, ask questions, and let it answer in text or images through its
connected mouth. An LLM plays with it and shows model answers, a classifier rewards good ones, and a precomputed corpus feeds it
alongside. Repeat until it stops improving.

## Python as physics

The ball world of coding. State = the variables, action = the next line, consequence = the variables afterwards.

```
x = 3        {x: 3}
y = x * 2    {x: 3, y: 6}
x = y - 1    {x: 5, y: 6}
```

- An open base LLM (Mistral or similar) writes tiny programs. The interpreter, in a sandbox, decides what is true.
- Test: imagine the state N lines ahead without running the code. Does it find shortcuts (a loop adding 2 a hundred times = +200)?
- A script can also draw something, so one program gives both a text answer and an image answer.
- The real coding sessions, filtered down to "tried X, Y happened", are the final exam and not the textbook.

## Who does what

| Role | Job | Must not |
|---|---|---|
| Core (JEPA) | **is the world**: what it imagines is what the mouth talks about | receive the reward |
| Experience (simulator, interpreter, data) | what the core learns from, by prediction | grade the mouth |
| LLM | invents programs and questions; words model answers | decide what is true |
| Classifier | judges whether the answer is readable and on topic | outrank the core |
| Mouth | learns from model answers first, then from reward | send gradient into the core |

## Two separate grades (owner's correction: the core is the world)

- **Is the core right?** Core vs. experience. Fixed only by more prediction.
- **Is the mouth honest?** Mouth vs. core. Fixed only by training the mouth.

If the mouth were graded against outside truth while the core is wrong, it would learn to ignore the core and guess.
Honesty check: feed the answer back through the ears and compare it with the latent it came from. Keep the ears frozen during
this, or mouth and ears can agree on a private code.

## Lessons

1. Watch: the core predicts, no talking.
2. Copy: the mouth imitates model answers from the precomputed corpus.
3. Play: the mouth answers, the core (honest?) and the classifier (readable?) score it.
4. Choose games by learning progress, not by raw surprise (the noisy-TV trap).

## When one odd answer takes over

A reward loop invites this failure: one strange output scores well, gets repeated and crowds out the rest. Guards:

- Does not match the core = no reward, however nice it sounds.
- Keep corpus examples in every batch, and penalise drifting far from the "copy" stage model.
- Track distinct answers and the most common words. One word taking over = stop.
- Score with a second judge that is never used as reward. Reward up while that judge goes down = the classifier is being gamed.

## When it stops improving

A plateau is not proof of full capacity. Test a bigger core, more data and a different reward separately to see which one moves it.

## Later

Voice in and voice out, once text and image work.
