# S2 training and evaluation summary

## Training data and router

The S2 training-data run completed all 2,000 generations across 1,000 Hendrycks-Math training questions with zero runtime errors. Of the 981 usable pairs, retrieval corrected 53 answers and introduced 54 errors. Both methods answered 834 questions correctly and 40 incorrectly.

S0 answered directly, and S1 retrieved up to four ProofWiki passages using BGE and FAISS before answering. Both used the same frozen Qwen3.5-4B Q4_K_M solver with uncapped output. We fitted a class-balanced logistic regression router on the 981 training pairs. The router uses features from the question text, and a pair receives a positive label when S0 is wrong and S1 is correct. At inference, S2 uses the router's score to choose a single branch before generating an answer.

## Validation results

The validation run yielded 195 usable pairs from 200 separate Hendrycks-Math questions. Retrieval corrected six answers and introduced four errors. We selected the router's regularization and decision threshold on these validation pairs. The selected threshold was 0.4249, rounded to four decimal places.

| System | Correct answers | Accuracy | Questions with retrieval |
| --- | ---: | ---: | ---: |
| S0 direct answer | 179/195 | 91.79% | 0/195 (0.00%) |
| S1 always retrieve | 181/195 | 92.82% | 195/195 (100.00%) |
| S2 selective retrieval | 184/195 | 94.36% | 129/195 (66.15%) |

On these pairs, S2 answered three more questions correctly and selected retrieval for 66 fewer questions than S1. We computed the score by replaying the routing decisions against the saved S0 and S1 answers on the same validation pairs used to select the threshold.

## Held-out MATH-500 results

With the router and threshold fixed after validation, S2 answered 459 of 500 questions correctly (91.80%) and selected retrieval for 334 questions (66.80%). All 500 answers had scoring records, and the run reported zero runtime errors.
