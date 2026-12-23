# Rules of thumb

A short monologue. The figures and the proof are elsewhere ([LESSONS.md](LESSONS.md), [attempts/](attempts/README.md)); this is only what stays when they are forgotten.

In 1999 a game needed the inverse square root of a number, millions of times a second, and the honest way was too slow. Someone read the bits of the number as if they were another kind
of number, subtracted them from an odd constant, corrected once, and had an answer wrong by a fifth of a per cent. Nobody ever saw it in the lighting. Two ideas are in that trick, and most
of this repository is one or the other:

**Look at what the stored bits already tell you.** The best shortcut is an exact one. It costs nothing but thought, and it is usually hiding in how the number was packed.

**Know how wrong you may be.** Not "as little as possible": how wrong, *here*, before anyone could notice. An error is a budget. Leave it unspent and you have paid for exactness nobody asked for.

The second question only makes sense after the first has been answered well: another project, [radiance-gguf-pack](https://github.com/ErikBAndersen/radiance-gguf-pack), showed how little error a kernel need add at all.

The rest follows.

- Ask first what the thing could save. The most elegant kernel for a step that waits on memory saves nothing.
- Draw the calculation in the order it runs. What is blended forgives. What comes last forgives nothing. What picks a path can turn a crumb into a different road.
- What you were given and what you did with it are two different faults. Don't pay for one out of the other's purse.
- A small error that always leans the same way is worse than a larger one that can't make up its mind.
- The parts don't add up to the whole. Measure the whole.
- Write the guess down before the measurement. A guess made afterwards is always right, and teaches nothing.
- A test that passes because nothing happened looks exactly like a test that passed.
- Faster on the bench is a rumour. Faster in the server is news.
- Choose "good enough" as a number, and choose it early. Certainty costs more than the thing is worth, and the universe has an end date.
- Someone has done this before, probably in another field, under another name. Look for the whole idea, not only its pieces.

And when a rule here meets a measurement that says otherwise, believe the measurement and change the rule.
