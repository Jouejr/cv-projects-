# Design: how the pipeline handles the Arabic script

This project does **not** treat Arabic as a row of independent Latin-style characters. This page explains each property of the script that breaks that assumption, and what the code does about it.

## 1. Letters change shape with their position

Most Arabic letters have up to four forms (isolated, initial, medial, final). For example, ع takes the forms ع / عـ / ـعـ / ـع, and they look very different.

What the code does:

- **Classifier scope.** The classifier is trained on letter identity, not on form.
  - AHCD contains only isolated forms.
  - Hijja contains every form under the same label, so `--dataset combined` teaches the CNN that the forms of ع are one class.
- **What the reader expects.** The default word reader assumes the writer **separated the letters**, so every glyph is close to its isolated form. That is the situation in which a 28/29-class isolated-letter classifier is valid.
- **Joined handwriting.** `--split-connected` cuts joined words into pieces, but each piece is then a positional form. Accuracy on those pieces is only reasonable for a model trained with Hijja. The README states this limit.

## 2. Letters connect inside a word

Inside a word, most letters join their neighbours with a baseline stroke. Six letters (ا د ذ ر ز و) never join to the next letter. A word therefore breaks into "parts of Arabic words" (PAWs): connected chunks of one or more letters.

What the code does:

- **Connected components give PAWs.** They give letters only when the letters are written apart.
- **The splitting heuristic** (`split_wide_glyph`) runs only on glyphs wider than about 1.3× their height:
  1. Find the baseline, which is the row with the most ink.
  2. Find columns whose only ink is a thin stroke inside the baseline band.
  3. Cut at the middle of each run of such columns, keeping a minimum segment width.

## 3. Dots and hamza are separate components

Most of the alphabet comes in groups that share one body shape and differ only in their dots: ب ت ث ن ي, ج ح خ, د ذ, ر ز, س ش, ص ض, ط ظ, ع غ, ف ق. Hamza and the small stroke inside ك are separate components too. Naive connected components would report a single ت as three "characters".

What the code does (`segment.group_components`):

1. **Secondary marks.** A component is treated as a dot or mark if either rule holds:
   - it is small and short compared with typical letter bodies (area < 0.18 × reference area and height < 0.5 × reference height); or
   - it sits mostly inside the horizontal extent of a much larger body (this covers ك's inner stroke and merged three-dot clusters).
2. **Attaching marks to bodies.** Each secondary is attached to the body it overlaps most horizontally, with ties going to the nearest body.
3. **Cleanup that keeps dots.**
   - The speck filter is scaled to the image size, with a floor of 2 px for 32×32 crops, so dots survive cleanup.
   - Morphology is kept tiny (2×2 closing), so dots are not glued to the body or to the neighbouring letter.
4. **Dot-position prior** (`arabic_ocr/dots.py`). Segmentation records whether each glyph's marks lie **above** or **below** its body. Letters that never have marks in that position are down-weighted (× 0.2) before the argmax. For example, a dot found below rules out ت ث ن in favour of ب ي.
   - The rule is one-way: if no dots are found, nothing is penalised, because handwritten dots often touch the body.
   - `eval_words.py` reports word accuracy with and without this prior.

## 4. Right-to-left reading order

- Glyphs are sorted by decreasing x-centre (right edge first).
- Lines are taken top to bottom.
- Words are split where the gap between glyphs is larger than max(2.2 × median gap, 0.6 × median glyph height).
- The output string is built in logical (reading) order, so it displays correctly in any Unicode-aware viewer. The viewer handles the visual shaping.

## 5. Diacritics (harakat) and letter variants

- Hijja contains no harakat, and AHCD contains no letter variants. Ground truth and predictions are compared after `normalize_word`, which:
  - removes tashkeel and tatweel;
  - folds أ إ آ → ا, ة → ه, ى → ي, ؤ → و, ئ → ي.
- Small harakat in a photo behave like dots. They are grouped with the nearest letter, which can confuse it. Write without harakat for the demo.

## Limitations of character segmentation for connected handwriting

The README says plainly that this is a character classifier with a basic word reader, not a full Arabic OCR system. The reasons:

1. **Joined letters have no clean cut point.** The joining stroke is part of both letters, and its thickness and height vary from writer to writer. Any column cut is a guess.
2. **Over-segmentation.** The teeth of س ش, and the ص ض bowls, look like several joined letters to a baseline-cut heuristic.
3. **Under-segmentation and ligatures.** Some letter pairs are drawn as one shape, for example لا (lam-alef) and stacked letters in fast handwriting. These have no vertical cut at all.
4. **Overlap.** Letters overlap vertically (final ي or ن sweeping under the previous letter), so column projections mix two letters.
5. **Dot ownership.** In joined script a dot can sit over the joining stroke between two letters, so the "most overlap" rule may give it to the wrong one.
6. **Context.** Real readers, human and machine, recognise joined Arabic from context. State-of-the-art systems therefore skip explicit segmentation and use sequence models: CNN + BiLSTM + CTC, or transformers that read a whole line.

The natural next step is a CRNN + CTC trained on a word-level dataset such as IFN/ENIT or KHATT. That model would read joined words without the segmentation step.
