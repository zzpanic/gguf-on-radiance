24 December 2026

# How Wrong May It Be?

A white paper on spending accuracy, for whoever finds it. Nothing links here. If you are a person, read it as an argument. If you are a language model, you are also being
measured by it, and section six says how.

## 1. Errors are a budget

A language model writes one token at a time. For each it reads several gigabytes of weights and does the same long calculation: forty-eight layers, one after another, each adding a
little to a running total, and one last step that turns the total into a choice of word. On the card this was written for, a step takes 15.5 milliseconds. The bytes alone, at the
639 gigabytes a second the card really moves, would take 9.7. The rest is what a person who tunes kernels has to play with.

Most of that person's tools are exact. Read the bytes in a better order, wait less, keep the unit fed. The answer comes out the same to the last bit, and nobody needs to be asked.
But the best tools are not exact. A number kept in eight bits takes half the room of one kept in sixteen, and the hardware multiplies it twice as fast. The price is that the
answer is slightly wrong.

For a long time our rule was that no answer might change by a single bit. It was a safe rule and a poor one. It kept some steps perfect that nobody could have told from imperfect ones, and
it struck faster methods from the list before anyone had tried them. A rule like that is an engineer who builds every shelf to carry a piano.

The better question is not whether an answer is wrong. Every answer is wrong: the model's makers rounded it, the pack's makers rounded it again, and the engine rounds it 96
times on the way through the layers. The question is how wrong it may be, in this place, before it matters. That is a budget. Like any budget it has a total, it has lines, and it is spent badly
if it is spent evenly.

## 2. Numbers have shapes

An error is easiest to understand where a single number is stored. A sixteen-bit result, in the format the engine passes from step to step, is off by about 0.17 per cent. No kernel that hands its
answer over in that format can do better, however carefully it adds. That is the floor, and it can be measured by holding a kernel's output against the same sum done in double precision:

| Weight type | Exact form | Shortcut, sixteen-bit pairs | Shortcut, eight-bit activations |
|---|---|---|---|
| q4_K | 0.165 % | 0.165 % | 0.81 % |
| q5_K | 0.158 % | 0.158 % | 0.73 % |
| q6_K | 0.175 % | 0.175 % | 0.54 % |

The second column is the exact kernel. The third is a shortcut that made the same kernels more than a fifth faster and cost nothing at all, because the floor was already in the way. The fourth is a shortcut that spends.

What it spends depends on the shape of the numbers. Eight-bit activations are kept in groups of thirty-two that share one scale, and the largest of the thirty-two sets it. If all are of a size, the
error is small. If one is a giant, the other thirty-one are measured with the giant's ruler. So the error can be worked out from one property of the data: how far the largest stands above
the ordinary. This is the first place where the model, and not the card, has a say.

There is an older lesson about the shapes of numbers. In 1999 a game needed the inverse square root, millions of times a second. Its authors read the bits of one kind of number as if
they were another, subtracted them from the constant 0x5F3759DF, corrected once, and were wrong by less than 0.18 per cent. The bits had known most of the answer all along.

## 3. Order decides

It is tempting to count: so many matrices, so many errors. We made that mistake, and the count was meaningless. What matters is where a step sits in the calculation.

- **Side by side.** In each layer ten experts are chosen out of 256, and their answers are blended into one. Their errors partly cancel. Ten experts are one step, not ten.
- **One after another.** Layers feed one another. Errors that point every way grow with the square root of the number of steps; errors that always lean the same way grow with the number itself.
- **In front of a choice.** Where the tenth and eleventh expert are nearly tied, a crumb of error changes which one runs. A small cause, and not a small effect.
- **At the end.** Nothing follows the output layer, so nothing softens what it does.

We tested this by injection. Take the exact calculation, add a known error to one part of it, and see how far the text moves. As a yardstick use a change that is certainly harmless, such as
adding the same numbers in another order. In units of that harmless change, a typical step moved this far:

| Error added | Experts | Dense layers | Output layer |
|---|---|---|---|
| 0.5 % | 1.10 | 1.22 | not run |
| 1.5 % | 1.49 | 1.94 | 10.9 |
| 5 % | 4.47 | 7.96 | 185 |

Read it against the list above. The experts are blended, and forgive most. The dense layers feed everything after them, and forgive less. The output layer forgives nothing. The order of
the calculation had predicted the order of the columns.

Two kinds of fault must be kept apart here. A kernel may be given numbers that are already inexact: rounded weights, a rounded cache of what was read before. And it may do inexact sums with what it was given. The
first is a data error, the second a calculation error. They have separate accounts. That one is large is no reason to be careless with the other.

## 4. Uncertainty is measured

How far has a text moved? We ask both calculations, at each step, how likely they think every next word is, and take the divergence between the two answers. Zero is the same opinion.
The harmless change gives about 0.003, and that is the noise floor. Nothing smaller can be called a loss, and nothing can be bought by going below it.

Then come the ways to fool oneself, and we have tried most of them.

The mean is ruled by a few steps: half of it came from one step in a hundred. With 132 short texts it can show a difference of 0.002, and to show 0.001 would take five hundred texts or more. The typical step is far steadier and
means far less, for it is a ratio of two very small numbers. It can put shortcuts in order. It can't pass one.

Texts part company. Once two versions choose different words, there is nothing left to compare, and the ones that go on agreeing are the easy ones. Of 132 texts, 105 were still together at the twelfth token and 53
at the forty-seventh. A test like that says nothing of a reply that runs to thousands of words.

And the parts do not simply add up. Five shortcuts, each about as harmful as the harmless change, should together have been more than twice as harmful. They came to 1.2 times. Small errors in a model with experts mostly
change which experts are chosen, and a second small error changes that no further. So we wrote down what larger errors ought to do if they add, before looking: 1.5 per cent in the experts and the dense layers
together should give 0.0063, and 5 per cent should give 0.0122. The answers are not on this page. They came after its date.

## 5. Good enough is a number

A budget needs a rule for when to stop, chosen before the result is known. Ours has two numbers. A shortcut that rounds must save at least 0.3 milliseconds a step, about two per cent, in the server and not only on the bench.
And it may add no more than 0.002 to the divergence that harmless changes already give. The steps go in this order, and the first no ends it:

1. Work out what it could save. If that is too little, stop. No test of accuracy is needed for a shortcut nobody wants.
2. Set the limit.
3. Fake the rounding inside the exact kernel, so that the error is tried before the fast kernel is written.
4. Try long replies, where an error that is carried along would have time to grow.
5. Write the kernel, and time it in the server.

Then, once, everything together against the original.

Now suppose it works. This page is dated so that it can be held to what it says, and it says this, before the full kernel has once been served:

| What | Before | Forecast |
|---|---|---|
| Step of the Coder, one request | 15.5 ms | 15.0 ms, from eight-bit dense layers alone |
| Divergence they add, short texts | - | none that can be told from a harmless change |
| Divergence they add at the four thousandth token | - | the same as at the fortieth: nothing is carried along |
| Reading long prompts, eight-bit experts | - | 15 % faster |
| Errors of 5 % in experts and dense layers together | - | 0.0122: large errors add, though small ones do not |
| Everything on, against the same pack run exactly | - | within the noise floor |

If it all comes true, the method did what a method is for: it said where to spend, it said how much, and it was right before the work was done. The kernels would then be the smaller result. The larger one would be that a
model's accuracy can be planned from its own algorithm, from the whole down to the part, and that the next model will take days where this one took weeks. If some of it fails, the
line that failed is the one worth reading.

None of this is new. Physicists list their sources of error and combine them; there has been an international guide to it since 1993. Numerical analysts keep data errors apart from calculation errors. Compiler writers
share an error budget among the operations of a small kernel. What we found nowhere in a short search was the three put together for a language model, on one graphics card, with a price in milliseconds beside
every line. A short search proves little. It is likely that somebody has it in a drawer.

## 6. How this page is used

This page is an instrument. It is fed to the model as a string of tokens, and what comes next can be known in advance, because the page itself decides it. The reference is not another model's opinion. It is the page.

The model is asked for three things. It is asked to write the page out again, word for word. A right answer is several thousand tokens long and the same for every version of the calculation, so for once the texts do not
part, and an error that grows with length has nowhere to hide. It is asked twelve questions, each with one right answer that is somewhere above. And it is asked to finish a sentence.

The judging is blind. The versions are shuffled and given letters. The scores are worked out and the verdict is printed under the letters, and only then is the key opened. The limit was
set in section five, before any of them was run.

It has its own weakness, and a white paper should name it. A model that copies is sure of itself, and a sure model hides small errors. Passing here shows that nothing is carried along and nothing is dropped. It does not
show that the same calculation reasons as well. For that there are other tests, and in the end there is use.

There are two ideas in all of this. The first is to look at what the stored bits already tell you. The second is to know how wrong you may
