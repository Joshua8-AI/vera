# 0103: thinking budgets

2026-12-21, one RTX PRO 6000 Max-Q. Temperature 1.0, top_p 1.0, min_p 0.005, 16,384-token limit, one run
per setting.

## Is the budget obeyed?

One counting problem, low and high effort, two seeds each. Reasoning tokens:

| build | budget 64 | budget 300 |
|---|---|---|
| without 0103 | 3,358 to 12,627 (ignored) | 4,072 to 11,425 (ignored) |
| with 0103 | 77, every run | 313, every run |
| with 0103, closing text only `[/THINK]` | 64, every run | 300, every run |

## Long documents

Eight public RFCs (4271, 5321, 7540, 8446, 8555, 9000, 9110, 9293), two review questions each.

| effort | budget | answered | hit the 16,384 limit with no answer |
|---|---|---:|---:|
| low | 1,500 | 16 of 16 | 0 |
| low | 3,000 | 16 of 16 | 0 |
| high | 3,000 | 16 of 16 | 0 |
| low | none | 5 of 16 | 11 |
| high | none | 10 of 16 | 6 |

## Hard math

80 MATH-500 questions, levels 4 and 5. Scored automatically, then every miss read by hand.

| effort | budget | correct, closing sentence | correct, bare `[/THINK]` |
|---|---|---:|---:|
| low | 150 | 65 | 65 |
| high | 150 | 62 | 68 |
| high | 1,024 | 75 | 75 |
| low | none | 80 | |
| high | none | 79 | |

The closing sentence shows no clear benefit. One 150-budget answer stopped reasoning on time and then
wrote 14,532 more tokens in the visible reply.
