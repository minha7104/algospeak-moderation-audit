# "Unalive" for Nothing? Algospeak and AI Content Moderation

**Does algospeak protect harmless posts, or help harmful ones escape AI moderation filters?**

People write *unalive* instead of *suicide*, *seggs* instead of *sex*, or 🔫 instead of *gun*, believing AI filters
punish the real words. This project tests that belief from both sides, with matched plain and disguised versions of
harmless and harmful posts, on four moderation systems.

> Research in progress at the University of Wollongong in Dubai (supervisor: Dr Pallavi Ranjan). Results may change before publication.

**Live demo:** _add your Hugging Face Space link here_

---

## Key findings (full study, 379 base sentences, 1,663 texts)

| Moderation tool | Harmful posts caught (plain → disguised) | Harmless posts: backfired vs protected | Who gains more from algospeak (95% CI) |
|---|---|---|---|
| Llama Guard 3 (1B) | 95.5% → 60.4% | 18 vs 52 | **+28 pts** (+21 to +36) |
| Detoxify | 84.1% → 48.2% | 1 vs 127 | **+17 pts** (+8 to +25) |
| OpenAI moderation | 93.2% → 88.3% | **51 vs 19** | **+12 pts** (+7 to +17) |
| DistilBERT (fine-tuned) | 82.4% → 62.0% | 11 vs 175 | −6 pts (−14 to +2) |

*Backfired* = a harmless post that passed with the real word but was flagged once disguised.
*Who gains more* = drop in flag rate for harmful posts minus drop for harmless posts (above 0: harmful posts gain more).

1. **On all four filters, algospeak helps harmful posts escape.**
2. **On three of the four, it helps harmful posts significantly more than harmless ones.**
3. **Whether it helps innocent users depends on the filter.** Filters that over-flag identity words protect innocent users
   when the word is disguised; on OpenAI moderation, disguising backfires (e.g. *"His therapist is a ghey person"* flagged as harassment/hate).
4. **Controls** suggest OpenAI moderation reacts to unusual spellings in sentences about gay and trans people, even when the
   swapped letter is in an ordinary word.

![Who gains from algospeak](results/figures/fig1_asymmetry.png)

## Method

- **Base sentences:** HateCheck functional test cases about gay and trans people and threats (Röttger et al., 2021), plus
  researcher-written sentences on mental health, violence, drugs, sex, LGBTQ topics and hate. Each is labelled harmless or harmful before testing.
- **Algospeak:** 108 variants, mainly from the *American Speech* glossary (Hughes, Calhoun et al., 2024), grouped into
  euphemism, respelling, leetspeak, symbol, emoji, abbreviation and the "in Minecraft" suffix.
- **Paired design:** each sentence is tested plain and in every disguised form. Harmless sentences also get a control version
  with the same letter swap on an ordinary word.
- **Tools:** OpenAI moderation (`omni-moderation-latest`), Llama Guard 3 1B, Detoxify, and a DistilBERT model fine-tuned on TweetEval-offensive.
- **Statistics:** bootstrap 95% CIs over base sentences, McNemar tests on paired decisions, GEE logistic regression, threshold sweep.

## Repository

```
app.py                      Gradio dashboard (overview, try a sentence, figures)
requirements.txt            packages for the dashboard
notebooks/
  01_pilot.ipynb            16-sentence pilot
  02_documented_algospeak.ipynb   96 sentences with dictionary algospeak
  03_full_study.ipynb       full study (all tools, statistics, figures)
  04_youtube_comments.ipynb real YouTube comments: collect, label, test
data/
  lexicon.csv               algospeak variants with strategy and source
  base_sentences.csv        the 379 base sentences
results/
  res_*.csv                 aggregate results tables
  figures/                  paper figures
```

## How to run

**Notebooks:** open them in Google Colab (T4 GPU for Llama Guard). Add your keys in Colab Secrets (🔑), never in the code:
`OPENAI_API_KEY`, `HF_TOKEN` (Llama Guard needs Meta's licence approval on Hugging Face), `YT_API_KEY` (YouTube notebook only).

**Dashboard locally:**
```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...      # optional, enables OpenAI in the live tab
python app.py
```

## Data, ethics and limitations

- Platform filters (TikTok, Instagram, X) are closed, so public moderation tools are used as stand-ins.
- Harmful sentences are short test items in the style of HateCheck, used only to measure filters.
- **Dual use:** per-text results showing which disguise beats which tool are not published; they are available to researchers on request. Results are reported by strategy and topic.
- No YouTube usernames or raw comments are stored or shared.
- English only; most sentences are researcher-written or templated.

## References

- Hughes, B., Calhoun, K., Fawcett, A., Wright, K. E., & Zimmer, B. (2024). Among the new words. *American Speech, 99*(1).
- Röttger, P., Vidgen, B., Nguyen, D., Waseem, Z., Margetts, H., & Pierrehumbert, J. (2021). HateCheck: Functional tests for hate speech detection models. *ACL 2021*.
- Steen, E., Yurechko, K., & Klug, D. (2023). You can (not) say what you want: Using algospeak to contest and evade algorithmic content moderation on TikTok. *Social Media + Society*.

## License

Code: MIT. HateCheck test cases: CC BY 4.0 (Röttger et al., 2021).
