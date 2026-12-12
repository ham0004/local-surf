# T5 pilot (rules: docs/v5/T5_pilot.md)

Tried 38 segments (one per train2 lecture).

| outcome | count |
|---|---|
| kept by filters | 30 |
| F1 | 5 |
| G3 copied from speech | 2 |
| G2 on the slide | 1 |

Validation by Qwen3-VL-4B on 30 filtered questions: kept (speech right, slide wrong) 7; speech only right 28; slide only right 21; question only right 24 (guessable share among kept: 4/7).

Kept share of tried segments: 18% (go rule: at least 30%).

## Kept questions

- **What role did the speaker attribute to the molecule identified this year?** ['It regulates the deubiquitination of TLRs.', 'It activates the PRR signaling pathway.', 'It is responsible for the post-translational modification of IL-1.', 'It initiates the production of Type I interferon.'] key C; speech: "this year we identified If. If 01:22 also responsible for the post translational modification of the Il one"
- **What reason does the speaker give for the reduced fat mass in individuals with this condition?** ['An excessive breakdown of stored triglycerides', 'An autoimmune destruction of adipose tissue', 'A genetic inability to produce leptin', 'A problem with the development of fat cells'] key D; speech: "These individuals have reduced fat masses as a result oftentimes of a defect in fat differentiation."
- **What does the speaker say the 'perceived expertise' survey is based on?** ['The total count of gestures supported by the system.', "The user's satisfaction with the menu layout.", 'The speed of navigating the graphical user interface.', 'The number of commands executable via gestures instead of the GUI.'] key D; speech: "It is based on how many commands can be executed by gesture input rather navigating the GUI menu."
- **What does the speaker warn against when asking survey questions about sensitive topics like alcohol use?** ['Making the respondent feel judged for their behavior.', 'Using technical language that is hard to understand.', 'Combining two distinct questions into one.', 'Using terms that can be interpreted in multiple ways.'] key A; speech: "Make sure someone's not going to be judging me, and you also don't want to say, understanding that you shouldn't be drinking during pregnancy."
- **What additional detail did the speaker provide about the Hummer method's performance regarding individual participants?** ['Most participants failed to reach an average entry rate of 10 words per minute.', 'Only half of the participants reached an average entry rate of 16 words per minute.', 'Every participant achieved an average entry rate of at least 16 words per minute.', 'Individual performance dropped significantly after the first session.'] key C; speech: "It is also interesting to note that every participant has reached an average entry rate of at least 16 words per minute"
- **Why does the speaker suggest paying attention to the variants found at the lowest frequency levels in the data?** ['They represent stable mutations present in every single cancer cell.', 'They indicate subclones that are expanding more rapidly than the original clone.', 'They are likely sequencing errors caused by insufficient coverage depth.', 'They show regions where the DNA sequencing process failed to align.'] key B; speech: "Remember what I said, the stuff at the bottom you can detect because it's growing faster than the parent."
- **Why does the speaker describe the consensus results as "really good numbers"?** ['It is typically challenging to get researchers and academics to agree.', 'The stakeholder group reached a higher consensus rate than the academic group.', 'The sample size for the academic group was larger than expected.', 'Every single item received unanimous approval from all groups involved.'] key A; speech: "but if any of you work with researchers or academics, it's really hard to reach consensus among that group"
