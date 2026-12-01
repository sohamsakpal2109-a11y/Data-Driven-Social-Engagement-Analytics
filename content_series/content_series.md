# Deliverable 5 - The Content Series: "Unspoken" (12 episodes, 4 weeks x 3 posts)

**Premise:** short videos naming the struggles everyone feels but nobody posts about. Each episode is deliberately
varied on the variables the A/B module tests (hook, format, caption style, time slot) so the analysis has clean signal.

| # | Topic | Hook (on-screen first 2s) | Format | Caption style | Post slot | 3-beat outline | CTA (drives Saves/Shares) |
|---|---|---|---|---|---|---|---|
| 1 | Social Anxiety | TEXT: "Leaving the party at 9:40 and calling it 'an early night'" | Short 25s | Story | Evening | Name the lie -> why the body does it -> permission to leave | "Send this to the friend who ghosts the group chat" |
| 2 | Social Anxiety | VISUAL: phone buzzing, hand hovering over reply | Short 30s | Question | Morning | Draft 5 times -> send nothing -> "reply later" never happens | "Save for when you owe 3 replies" |
| 3 | Overthinking | TEXT: "3am: replaying what I said in 2016" | Short 20s | Listicle | Night | 3 replays -> the loop -> one grounding line | "Tag your 3am brain" |
| 4 | Burnout | VISUAL: 14 open tabs, 1 coffee | Long 75s | Story | Evening | Productivity guilt -> body signals -> small rest rule | "Save this for your next Sunday scaries" |
| 5 | Loneliness | TEXT: "Surrounded by people and still lonely" | Short 35s | Question | Evening | Name it -> why it happens -> one tiny reach-out | "Send to someone you miss" |
| 6 | Dating | VISUAL: unread 'hey' for 3 days | Short 20s | Listicle | Afternoon | 3 situationship signs -> why we stay -> exit line | "Save the exit line" |
| 7 | Career Confusion | TEXT: "Everyone is 'building something'. I'm building a to-do list." | Long 90s | Story | Morning | Comparison trap -> reframe -> 1 experiment this week | "Share with your lost-in-life friend" |
| 8 | Friendship | VISUAL: group chat gone silent | Short 30s | Question | Night | Drift isn't failure -> 3 maintenance habits -> text template | "Save the template, use it today" |
| 9 | Self-Doubt | TEXT: "Waiting to be found out at work (again)" | Long 80s | Listicle | Evening | Imposter loop -> 3 evidence-based rebuttals -> note-to-self | "Screenshot for bad days" |
| 10 | Social Anxiety | TEXT: "Rehearsing ordering coffee" | Short 20s | Listicle | Evening | 3 rehearsals -> why it's normal -> tiny exposure | "Tag a fellow rehearser" |
| 11 | Burnout (trend: digital burnout) | VISUAL: screen-time report | Short 30s | Story | Night | Number shock -> what it costs -> 1 phone-free hour | "Send to your doomscrolling twin" |
| 12 | Overthinking (trend: overthinking at night) | TEXT: "Why does my brain start debating at 11pm?" | Long 70s | Question | Night | Debate -> why night is worse -> 3-min brain dump | "Save for tonight" |

## Production rules
- Hook visible in the first 2 seconds; caption first line = the hook sentence (tests caption style cleanly).
- Replace hashtags with 3 topic tags max; reuse the same tags per topic so comments/hashtags map to topics.
- Reply to the first 10 comments of every post in relatable language - this feeds the NLP dataset.
- After 4 weeks, run `python run_pipeline.py --source csv ...` on the real numbers and compare against the Recommender plan.
- Be mindful: these are mental-wellbeing-adjacent topics. Keep tone supportive, avoid diagnosing, and add a gentle "talk to someone you trust / a professional" line where relevant.
