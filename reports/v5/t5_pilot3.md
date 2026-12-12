# T5 pilot 3: questions written by hand (rules: docs/v5/T5_pilot3.md)

Segments: 38. Written file sha256: 270b2c47830ff37dad05f8b9ce70a6fa193aa145020bfd02fb8ed59f258859cd.

| outcome | count |
|---|---|
| passed filters | 20 |
| skip | 18 |

Validation with Qwen3-VL-4B on 20 questions. Right in the hash order: speech only 95%, slide only 45%, question only 30%. Right in both orders: speech only 85%, slide only 30%, question only 15%.

Kept (all checks, both orders): **4 of 38**. Pilot 1 kept 7, pilot 2 kept 6.

**Go rule (numbers part): not met.** The 10-question reading check follows.

## Kept questions (hash order)

- `t5c:NIH-FDE28:1573.45` **Which method of noninvasive brain stimulation did the speaker mention just before asking about science fiction?** ['ultrasound', 'magnetic pulses', 'infrared light', 'direct current'] key A; speech: "brain stimulation non invasively, if you can believe that using the ultrasound"
- `t5c:Ubi-90F7A:54.45` **Where was the instrumented car driven during this experiment?** ['on a closed test track', 'in a driving simulator', 'inside a garage', 'on a public highway'] key C; speech: "the driver here is basically operating in a garage that was instrumented in order to do the experimentation"
- `t5c:CHI-2C9B1:204.45` **To keep remote tabletop sessions engaging, what did some community members propose?** ['shortening turn timers', 'simplifying the rules', 'using webcams more', 'adding voice chat'] key B; speech: "some community members suggested simplify the game rules so the game becomes easier to win"
- `t5c:Ubi-7180D:17.45` **Which classroom technique did the speaker say additionally boosts presentation effectiveness?** ['using frequent humor', 'pausing for questions', 'calling students by name', 'walking around the room'] key C; speech: "the ability for teachers to call students by name"
