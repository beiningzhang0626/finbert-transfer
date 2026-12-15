# A4 error annotation guidelines

Public copy of the original annotation rules. Dataset excerpts in the example column are omitted; the decision rules are unchanged.

## What you are doing

- Each row is a text that a sentiment model labelled wrongly. You see the correct label ("gold") and the model's wrong prediction.
- Pick the one category that best explains why the model got it wrong. You are explaining the error, not re-labelling the text (the only exception is GOLD).
- The model's name is hidden on purpose. Do not try to work it out.
- Work alone. Do not discuss rows with the other annotator until both of you have finished. Do not change labels after you finish.
- Choose one category per row from the dropdown. Write a note when the rules ask for one, or when you hesitated between two categories (write "alt: CODE").

## Background

- **Training data.** The models were trained only on Financial PhraseBank.
- **PhraseBank rows.** These are sentences from financial news. Finance-literate annotators labelled each sentence by its likely effect on the company or its investors. At least half of the annotators agreed on each label, so some labels are contested.
- **FiQA rows.** These are news headlines and short social-media posts about stocks.
  - Each row has a **target**, the company or ticker that was rated, and a **score** from -1 to 1 for the sentiment toward that target.
  - A score above 0.1 is labelled positive, below -0.1 negative, and anything between is neutral.
  - The model never saw the target. It read only the text.

## How to choose

Go down the steps in order and take the first category that applies.

1. **GOLD**: is the gold label itself doubtful?
2. **TARGET** (FiQA only): is the label about a company the text is not mainly about, so that the text's tone points elsewhere?
3. **MIXED**: does the text contain both a positive and a negative signal?
4. If the gold label is **neutral**, use **OVERREAD** if it applies, otherwise **OTHER**.
5. If the gold label is **positive or negative**, take the first that applies: **TRADING**, **FIGURES**, **EXPLICIT**, **EVENT**, **OTHER**.

## Categories


| Code  |  Use when  |  Do not use when |
| --- | --- | --- |
| GOLD  |  You would give the text a different label than gold, **and** you expect most finance readers would agree with you. Write your label in the note.  |  You can see why gold is right, even if you lean the other way. The text is only subtle or hard. |
| TARGET  |  FiQA only. The text names more than one company or asset. The target is not the main subject, and the label would be different for the main subject or the overall tone.  |  The target is the main subject, even if other companies are named. The target is a party to a deal (buyer, seller, or the company being bought) and the gold label matches what the deal means for it: that is EVENT. |
| MIXED  |  The text has a positive and a negative signal about the same subject, often joined by "despite", "as", "but", "although", "amid" or "however". The model went with the other side.  |  Only one side is present. |
| OVERREAD  |  Gold is neutral. The text states a fact, plan or description, but contains a word that sounds positive or negative on its own (for example growth, record, acquire, merger, accident, crisis). The prediction follows that word.  |  You think the model was right. That is GOLD. |
| TRADING  |  Gold is positive or negative, and the sentiment is carried by trading language. This covers positions and trades (long, short, calls, puts, bought, sold, added, entry, covered), chart and indicator talk (breakout, support, resistance, oversold, overbought, MACD, RSI, moving average, engulfing, double bottom, head and shoulders, HOD, doji, consolidation, bounce, upside, downside, price target) and informal market slang, figures of speech, sarcasm or emoji ("steaming up", "blast off", "cracking lower", "to the moon", ";)").  |  No trading language. A plain report of a price move ("shares fell 5%") is FIGURES. |
| FIGURES  |  Gold is positive or negative, and the label depends on whether a financial figure went up or down, or is good or bad. Examples: profit vs. loss, sales, costs, margins, market share, share price or index moves, % changes, "from X to Y", "compared with". This includes plain move words (rise, fall, jump, slump) when they describe a figure.  |  The key words are trading language (use TRADING). |
| EXPLICIT  |  Gold is positive or negative. The text has an everyday evaluative word or phrase with the gold polarity that is not about a figure (for example best, excellent, strong, worst, failure, setback, trouble, tough, praised). The model missed it.  |  The evaluative word describes a figure (use FIGURES). |
| EVENT  |  Gold is positive or negative, and there is no evaluative word. The polarity comes from knowing what a business event means for the company. Examples: winning an order or contract, a deal or acquisition, expansion, a new store or route, a product launch or approval, a partnership, a rating upgrade or downgrade, a dividend change, layoffs, a recall, a lawsuit, a fine, an executive leaving.  |  An evaluative word carries the sentiment (use EXPLICIT). |
| OTHER  |  Nothing above fits, the text is cut off or unreadable, or you cannot tell what it is about. Explain in the note.  |  One of the categories above fits, even loosely. |

## Tricky cases

- **Broken characters.** Strings like "Â£" or "â€™" are encoding errors in the data. Read past them, and use OTHER only if you cannot understand the text.
- **URLs, cashtags ($AAPL) and @mentions.** Ignore them unless they carry the meaning.
- **Analyst ratings.** An analyst upgrade, downgrade or "buy rating" is EVENT, unless trading language also carries the sentiment ("I'm long", "breakout"). In that case use TRADING, which comes first.
- **Gold neutral and you think the model was right.** That is GOLD, not OVERREAD.
- **Two categories seem to fit.** Take the one that comes first in the order, and write the other in the note as "alt: CODE".
- **Notes.** A note is required for GOLD (write the label you would give) and for OTHER (say why). Notes are optional otherwise.
- **Repeated text.** One text appears twice with different predictions. Label each row on its own.

## Columns in the Labels tab

| Column | Meaning |
|---|---|
| item | Row ID. P = PhraseBank, F = FiQA. |
| dataset, text type | Where the text comes from: PhraseBank news, FiQA headline, or FiQA post. |
| text | What the model read. |
| FiQA target, FiQA score | FiQA only: the rated company and the sentiment score toward it. |
| gold label | The correct label. |
| model prediction | The model's wrong label. |
| category | Your choice, from the dropdown. |
| note | See "Notes" above. |
