"""IFEval's verifiable instructions in plain Python: the subset that needs no langdetect or nltk.

Each check follows google-research's instructions.py (strict mode). Three instruction types need a library the
Halo image does not carry (response_language, number_sentences, capital_word_frequency): items using them are
left out of the set. english_capital and english_lowercase check the case only, without the language test.
"""

import collections
import json
import re


def _compare(count: int, relation: str, target: int) -> bool:
    if relation == "less than":
        return count < target
    if relation == "at least":
        return count >= target
    raise ValueError(f"unknown IFEval relation {relation!r}")


def _number_paragraphs(text: str, num_paragraphs: int) -> bool:
    paragraphs = re.split(r"\s?\*\*\*\s?", text)
    count = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if index in (0, len(paragraphs) - 1):
                count -= 1
            else:
                return False
    return count == num_paragraphs


def _nth_paragraph_first_word(text: str, num_paragraphs: int, nth_paragraph: int, first_word: str) -> bool:
    paragraphs = re.split(r"\n\n", text)
    count = sum(1 for paragraph in paragraphs if paragraph.strip())
    if nth_paragraph > count:
        return False
    paragraph = paragraphs[nth_paragraph - 1].strip()
    if not paragraph:
        return False
    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    found = ""
    for letter in word:
        if letter in {".", ",", "?", "!", "'", '"'}:
            break
        found += letter.lower()
    return count == num_paragraphs and found == first_word.lower()


def _postscript(text: str, postscript_marker: str) -> bool:
    if postscript_marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif postscript_marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + postscript_marker.lower() + r".*$"
    return bool(re.findall(pattern, text.lower(), flags=re.MULTILINE))


def _highlighted_sections(text: str, num_highlights: int) -> bool:
    single = [h for h in re.findall(r"\*[^\n\*]*\*", text) if h.strip("*").strip()]
    double = [h for h in re.findall(r"\*\*[^\n\*]*\*\*", text) if h.removeprefix("**").removesuffix("**").strip()]
    return len(single) + len(double) >= num_highlights


def _json_format(text: str) -> bool:
    body = text.strip()
    for fence in ("```json", "```Json", "```JSON", "```"):
        body = body.removeprefix(fence)
    try:
        json.loads(body.removesuffix("```").strip())
    except ValueError:
        return False
    return True


def _title(text: str) -> bool:
    return any(title.lstrip("<").rstrip(">").strip() for title in re.findall(r"<<[^\n]+>>", text))


def _two_responses(text: str) -> bool:
    responses = text.split("******")
    valid = []
    for index, response in enumerate(responses):
        if response.strip():
            valid.append(response)
        elif index not in (0, len(responses) - 1):
            return False
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


CHECKS = {
    "keywords:existence": lambda t, keywords: all(re.search(k, t, flags=re.IGNORECASE) for k in keywords),
    "keywords:frequency": lambda t, keyword, frequency, relation: _compare(
        len(re.findall(keyword, t, flags=re.IGNORECASE)), relation, frequency
    ),
    "keywords:forbidden_words": lambda t, forbidden_words: not any(
        re.search(r"\b" + w + r"\b", t, flags=re.IGNORECASE) for w in forbidden_words
    ),
    "keywords:letter_frequency": lambda t, letter, let_frequency, let_relation: _compare(
        collections.Counter(t.lower())[letter.lower()], let_relation, let_frequency
    ),
    "length_constraints:number_words": lambda t, num_words, relation: _compare(
        len(re.findall(r"\w+", t)), relation, num_words
    ),
    "length_constraints:number_paragraphs": _number_paragraphs,
    "length_constraints:nth_paragraph_first_word": _nth_paragraph_first_word,
    "detectable_content:number_placeholders": lambda t, num_placeholders: (
        len(re.findall(r"\[.*?\]", t)) >= num_placeholders
    ),
    "detectable_content:postscript": _postscript,
    "detectable_format:number_bullet_lists": lambda t, num_bullets: (
        len(re.findall(r"^\s*\*[^\*].*$", t, flags=re.MULTILINE)) + len(re.findall(r"^\s*-.*$", t, flags=re.MULTILINE))
        == num_bullets
    ),
    "detectable_format:constrained_response": lambda t: any(
        option in t.strip() for option in ("My answer is yes.", "My answer is no.", "My answer is maybe.")
    ),
    "detectable_format:number_highlighted_sections": _highlighted_sections,
    "detectable_format:multiple_sections": lambda t, section_spliter, num_sections: (
        len(re.split(r"\s?" + section_spliter + r"\s?\d+\s?", t)) - 1 >= num_sections
    ),
    "detectable_format:json_format": _json_format,
    "detectable_format:title": _title,
    "combination:two_responses": _two_responses,
    "combination:repeat_prompt": lambda t, prompt_to_repeat: (
        t.strip().lower().startswith(prompt_to_repeat.strip().lower())
    ),
    "startend:end_checker": lambda t, end_phrase: t.strip().strip('"').lower().endswith(end_phrase.strip().lower()),
    "startend:quotation": lambda t: len(t.strip()) > 1 and t.strip()[0] == '"' and t.strip()[-1] == '"',
    "change_case:english_capital": lambda t: t.isupper(),
    "change_case:english_lowercase": lambda t: t.islower(),
    "punctuation:no_comma": lambda t: "," not in t,
}


def follows_all(text: str, instruction_ids: list[str], kwargs: list[dict]) -> bool:
    """IFEval's strict prompt-level verdict: every instruction of the item holds for the response.

    As in IFEval's own scorer, a blank response follows no instruction.
    """
    return bool(text.strip()) and all(
        CHECKS[iid](text, **{k: v for k, v in kw.items() if v is not None})
        for iid, kw in zip(instruction_ids, kwargs, strict=True)
    )
