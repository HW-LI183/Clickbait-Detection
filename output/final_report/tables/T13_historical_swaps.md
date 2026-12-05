# Historical Body Replacement Checks

| Matching | Posts | Model | Correct body | Swapped body | Difference | 95% pair CI |
| --- | --- | --- | --- | --- | --- | --- |
| Lexical/length matching | 1552 | LR | 0.7859 | 0.6822 | 0.1038 | [0.07734616575829285, 0.13240209238382342] |
| Lexical/length matching | 1552 | SVM | 0.7940 | 0.6925 | 0.1015 | [0.07708459315924493, 0.12860157663117727] |
| Same-host matching | 76 | LR | 0.8042 | 0.7317 | 0.0726 | [-0.015454139201506067, 0.1641527588652768] |
| Same-host matching | 76 | SVM | 0.8212 | 0.7741 | 0.0471 | [-0.03740702860091417, 0.13049547805425005] |
| Reviewed topic subset: matched_body | 14 | LR | 0.8571 | 0.8571 | 0.0000 | Not estimated |
| Reviewed topic subset: matched_body | 14 | SVM | 0.8571 | 0.8571 | 0.0000 | Not estimated |
| Reviewed topic subset: matched_body_topic_only | 42 | LR | 0.9631 | 0.8894 | 0.0737 | Not estimated |
| Reviewed topic subset: matched_body_topic_only | 42 | SVM | 0.8980 | 0.9293 | -0.0313 | Not estimated |

Historical exploratory validation only; no new swaps performed. Same-host reviewed topic subset has only 14 posts with no aggregate difference. The broader score drop is not proof of semantic matching. Reviewed topic fit was AI-assisted, without independent adjudication.
