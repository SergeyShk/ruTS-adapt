import math
from dataclasses import replace

import pytest
from ruts.constants import LEVEL_NORMS

from ruts_adapt.attempts import (
    Attempt,
    Outcome,
    Result,
    best,
    candidate,
    critique,
    mtld_drop,
)
from ruts_adapt.measure import Target, measure, number
from ruts_adapt.tasks import FactCheck, FactStatus
from tests.samples import DECREE, FACTS, KEPT, MEDIUM, SIMPLE, verdict

TARGET = Target.from_grade(2)
SIMPLE_M = measure(SIMPLE)
TERMS = "Хлоропласты синтезируют углеводы. Фотосинтез преобразует электромагнитную энергию."
PLAIN = "Кот спит на теплом окне, а пес лежит у двери и ждет нас."
# Одно предложение в 44 слова из коротких слов: сводный класс 4.5
CHAIN = (
    "Жил-был кот, и он все дни спал у печки, а по ночам он шел в сад и там ловил мышей, "
    "и все в доме его любили и звали Васей, а он мурлыкал и ел из миски суп и кашу, "
    "и так шли его дни."
)


def attempt(number=1, text=SIMPLE, checks=KEPT.checks, gap=None):
    measurement = measure(text)
    gap = TARGET.gap(measurement.grade) if gap is None else gap
    return Attempt(number, text, measurement, checks, FACTS, gap, 330)


def test_accepted():
    assert attempt().accepted
    assert attempt().lost == attempt().distorted == []


@pytest.mark.parametrize(
    ("text", "checks"),
    [
        (MEDIUM, KEPT.checks),
        (SIMPLE, verdict(FactStatus.KEPT, FactStatus.LOST).checks),
        (SIMPLE, verdict(FactStatus.DISTORTED, FactStatus.KEPT).checks),
    ],
    ids=["level", "lost", "distorted"],
)
def test_not_accepted(text, checks):
    """Принимается только попытка на уровне цели без искаженных и потерянных фактов"""
    assert not attempt(text=text, checks=checks).accepted


def test_lost_distorted():
    checks = verdict(FactStatus.DISTORTED, FactStatus.LOST).checks
    assert attempt(checks=checks).distorted == [checks[0]]
    assert attempt(checks=checks).lost == [checks[1]]


def test_best():
    """Сначала сохранность смысла, затем близость к цели, затем более ранняя попытка"""
    lossless_far = attempt(1, gap=5.0)
    lossy_close = attempt(2, checks=verdict(FactStatus.KEPT, FactStatus.LOST).checks, gap=0.0)
    lossless_near = attempt(3, gap=-1.5)
    lossless_near_late = attempt(4, gap=1.5)
    assert best([lossless_far, lossy_close]) is lossless_far
    assert best([lossless_far, lossy_close, lossless_near]) is lossless_near
    assert best([lossless_near_late, lossless_near]) is lossless_near
    assert best([lossy_close]) is lossy_close


def test_candidate():
    """Итог - последняя попытка, если принята, иначе лучшая"""
    lossless_far = attempt(1, gap=5.0)
    accepted = attempt(2)
    assert candidate([lossless_far, accepted]) == Result(Outcome.ACCEPTED, SIMPLE, accepted)
    lossy = attempt(2, checks=verdict(FactStatus.KEPT, FactStatus.LOST).checks)
    assert candidate([lossless_far, lossy]) == Result(Outcome.BEST, SIMPLE, lossless_far)


def test_candidate_skips_rejected():
    """Возвращенная проверяющим попытка не становится кандидатом снова"""
    accepted = attempt(1)
    worse = attempt(2, text=MEDIUM)
    assert candidate([accepted, worse], after=1) == Result(Outcome.BEST, MEDIUM, worse)
    assert candidate([accepted, worse]).attempt is accepted


def test_candidate_after_rejection():
    """После возврата кандидат - только попытки после него, даже если более ранняя лучше"""
    first, unseen, rewritten = attempt(1, gap=5.0), attempt(2, gap=1.0), attempt(3, gap=4.0)
    assert candidate([first, unseen, rewritten], after=2).attempt is rewritten


def test_critique_too_complex():
    current = attempt(text=MEDIUM, checks=KEPT.checks)
    text = critique(current, [current], measure(DECREE), TARGET, FACTS)
    assert text.splitlines() == [
        "Попытка 1 читается как «аспирантура (старше 22 лет)» (сводный класс 25,5), "
        "цель - «1-3-й класс (6-8 лет)»: текст сложнее цели на 22,5 класса.",
        "Сейчас в среднем 13,0 слова в предложении (в исходном 18,0), 4,00 слога и 9,08 буквы "
        "в слове (3,61 и 8,33), 46,2% слов от пяти слогов (50,0%).",
        "В текстах для этого уровня обычно 7,4-10,3 слова в предложении, 4,54-4,96 буквы "
        "в слове и не больше 1,9% слов от пяти слогов.",
        "Делите длинные предложения и заменяйте длинные и многосложные слова короткими.",
    ]


def test_critique_short_sentences_complex():
    """Сложный текст с короткими предложениями: упрощать слова, а не дробить фразы"""
    current = attempt(text=TERMS)
    assert current.gap > 0
    assert current.measurement.words_per_sent <= TARGET.norm["words_per_sent"][1]
    text = critique(current, [current], measure(DECREE), TARGET, FACTS)
    assert text.splitlines()[-1] == (
        "Предложения уже не длиннее, чем в текстах этого уровня: не дробите их дальше, "
        "а заменяйте длинные слова и термины короткими и простыми."
    )


def test_critique_short_words_complex():
    """Сложный текст из коротких слов: делить предложения, а слова не трогать"""
    current = attempt(text=CHAIN)
    assert current.gap > 0
    text = critique(current, [current], measure(DECREE), TARGET, FACTS)
    assert text.splitlines()[-1] == (
        "Слова уже не длиннее, чем в текстах этого уровня: делите длинные предложения."
    )


@pytest.mark.parametrize(
    ("grade", "text", "advice"),
    [
        (
            8,
            TERMS,
            "Предложения уже короткие: не дробите их дальше, "
            "а заменяйте длинные слова и термины короткими и простыми.",
        ),
        (
            10,
            CHAIN,
            "Предложения уже длинные: не объединяйте их дальше, "
            "а используйте более точные и длинные слова.",
        ),
    ],
    ids=["simplify-short", "complicate-long"],
)
def test_critique_no_norm(grade, text, advice):
    """Ступень без норм: совет смотрит на крайние длины предложения, а не только на направление"""
    target = Target.from_grade(grade)
    current = attempt(text=text, gap=target.gap(measure(text).grade))
    critique_text = critique(current, [current], measure(DECREE), target, FACTS)
    assert critique_text.splitlines()[-1] == advice


def test_critique_overshoot():
    """Текст усложняли и перескочили цель: просто сложнее цели, а не «все еще»"""
    target = Target.from_grade(5)
    current = attempt(text=MEDIUM, gap=target.gap(measure(MEDIUM).grade))
    text = critique(current, [current], measure(SIMPLE), target, FACTS)
    assert "текст сложнее цели на 19,5 класса." in text
    assert "все еще" not in text


def test_critique_too_simple():
    target = Target.from_grade(10)
    current = attempt(gap=target.gap(measure(SIMPLE).grade))
    text = critique(current, [current], measure(DECREE), target, FACTS)
    assert "текст проще цели на 9,0 класса" in text
    assert "В текстах для этого уровня" not in text
    assert text.endswith(
        "Объединяйте короткие предложения и используйте более точные и длинные слова."
    )


def test_critique_short_sentences_simple():
    """Простой текст с предложениями короче нормы ступени: объединять предложения"""
    target = Target.from_grade(5)
    current = attempt(gap=target.gap(measure(SIMPLE).grade))
    text = critique(current, [current], measure(DECREE), target, FACTS)
    assert (
        text.splitlines()[-1] == "Предложения короче, чем в текстах этого уровня: объединяйте их."
    )


def test_critique_long_sentences_simple():
    """Простой текст с предложениями не короче нормы: удлинять слова, а не фразы"""
    target = Target.from_grade(5)
    current = attempt(text=PLAIN, gap=target.gap(measure(PLAIN).grade))
    assert current.gap < 0
    assert current.measurement.words_per_sent >= target.norm["words_per_sent"][0]
    text = critique(current, [current], measure(DECREE), target, FACTS)
    assert text.splitlines()[-1] == (
        "Предложения уже не короче, чем в текстах этого уровня: не объединяйте их дальше, "
        "а используйте более точные и длинные слова."
    )


@pytest.mark.parametrize(
    ("grade", "gap", "features", "advice"),
    [
        (
            2,
            1.0,
            {"words_per_sent": LEVEL_NORMS["fiction"][1]["words_per_sent"][1]},
            "Предложения уже не длиннее, чем в текстах этого уровня: не дробите их дальше, "
            "а заменяйте длинные слова и термины короткими и простыми.",
        ),
        (
            2,
            1.0,
            {
                "words_per_sent": 12.0,
                "letters_per_word": LEVEL_NORMS["fiction"][1]["letters_per_word"][1],
            },
            "Слова уже не длиннее, чем в текстах этого уровня: делите длинные предложения.",
        ),
        (
            8,
            1.0,
            {"words_per_sent": LEVEL_NORMS["fiction"][4]["words_per_sent"][1]},
            "Предложения уже короткие: не дробите их дальше, "
            "а заменяйте длинные слова и термины короткими и простыми.",
        ),
        (
            8,
            1.0,
            {"words_per_sent": LEVEL_NORMS["fiction"][4]["words_per_sent"][1] + 0.1},
            "Делите длинные предложения и заменяйте длинные и многосложные слова короткими.",
        ),
        (
            10,
            -1.0,
            {"words_per_sent": LEVEL_NORMS["fiction"][10]["words_per_sent"][1] - 0.1},
            "Объединяйте короткие предложения и используйте более точные и длинные слова.",
        ),
        (
            10,
            -1.0,
            {"words_per_sent": LEVEL_NORMS["fiction"][10]["words_per_sent"][1]},
            "Предложения уже длинные: не объединяйте их дальше, "
            "а используйте более точные и длинные слова.",
        ),
        (
            2,
            -1.0,
            {"words_per_sent": LEVEL_NORMS["fiction"][1]["words_per_sent"][0]},
            "Предложения уже не короче, чем в текстах этого уровня: не объединяйте их дальше, "
            "а используйте более точные и длинные слова.",
        ),
        (
            2,
            -1.0,
            {"words_per_sent": LEVEL_NORMS["fiction"][1]["words_per_sent"][0] - 0.1},
            "Предложения короче, чем в текстах этого уровня: объединяйте их.",
        ),
    ],
    ids=[
        "words-q3",
        "letters-q3",
        "short-sentence",
        "above-short",
        "below-long",
        "long-sentence",
        "words-q1",
        "below-q1",
    ],
)
def test_advice_thresholds(grade, gap, features, advice):
    """Пороги совета у самых границ нормы ступени, без норм - у верха норм 4-6 и 10-11 из ruTS"""
    current = Attempt(1, SIMPLE, replace(SIMPLE_M, **features), KEPT.checks, FACTS, gap, 330)
    text = critique(current, [current], measure(DECREE), Target.from_grade(grade), FACTS)
    assert text.splitlines()[-1] == advice


def between(grade):
    """Критика попытки 3 из трех: 2 и 1 сложнее ступени цели, 3 проще"""
    target = Target.from_grade(grade)
    harder = attempt(1, text=MEDIUM, gap=target.gap(measure(MEDIUM).grade))
    other = attempt(2, text=DECREE, gap=target.gap(measure(DECREE).grade))
    easier = attempt(3, gap=target.gap(measure(SIMPLE).grade))
    return critique(easier, [other, harder, easier], measure(DECREE), target, FACTS)


def test_critique_between():
    """Ступень без норм, попытки по обе стороны: признаки между ближайшими вместо совета"""
    lines = between(8).splitlines()
    # Середина ступени 7-9 - класс 8: доля пути от попытки 3 (1.0) к попытке 1 (25.5)
    share = (8 - 1.0) / (25.5 - 1.0)
    words = SIMPLE_M.words_per_sent + share * (13.0 - SIMPLE_M.words_per_sent)
    letters = SIMPLE_M.letters_per_word + share * (9.08 - SIMPLE_M.letters_per_word)
    assert lines[2] == (
        "Попытка 1 сложнее цели, попытка 3 проще: нужен текст между ними, "
        f"около {number(words, 0)} слов в предложении и {number(letters)} буквы в слове."
    )
    assert lines[3:] == [
        "Все попытки:",
        "2. Сводный класс 26,5: 18,0 слова в предложении, 8,33 буквы в слове, "
        "50,0% слов от пяти слогов",
        "1. Сводный класс 25,5: 13,0 слова в предложении, 9,08 буквы в слове, "
        "46,2% слов от пяти слогов",
        "3. Сводный класс 1,0: 4,3 слова в предложении, 5,23 буквы в слове, "
        "0,0% слов от пяти слогов",
    ]


def test_critique_between_norm():
    """Ступень с нормами: ориентир - нормы, признаков между попытками нет, история есть"""
    text = between(5)
    assert "В текстах для этого уровня обычно 10,1-14,6 слова" in text
    assert "между ними" not in text
    assert "Все попытки:" in text


def test_critique_facts():
    """На уровне цели - только факты: искаженные с цитатой и потерянные"""
    checks = [
        FactCheck(fact=1, status=FactStatus.DISTORTED, quote="правила о налогах"),
        FactCheck(fact=2, status=FactStatus.LOST, quote=""),
    ]
    current = attempt(2, checks=checks)
    text = critique(current, [current], measure(DECREE), TARGET, FACTS)
    assert text.splitlines() == [
        "Попытка 2 читается как «1-3-й класс (6-8 лет)» (сводный класс 1,0), "
        "цель - «1-3-й класс (6-8 лет)»: уровень достигнут, сохраните его.",
        "Искажены факты, верните их точный смысл:",
        "1. Постановление устанавливает порядок субсидий - в черновике: «правила о налогах»",
        "Потеряны факты, верните их:",
        "2. Субсидии возмещают недополученные доходы",
    ]


def test_critique_revised_facts():
    """После пересмотра по замечанию факты называются по новому списку, убранные - нет"""
    checks = [
        FactCheck(fact=1, status=FactStatus.LOST, quote=""),
        FactCheck(fact=2, status=FactStatus.DISTORTED, quote="правила о налогах"),
    ]
    current = attempt(2, checks=checks)
    revised = ["Есть новые правила", FACTS[1]]
    text = critique(current, [current], measure(DECREE), TARGET, revised)
    assert text.splitlines()[1:] == [
        "Искажены факты, верните их точный смысл:",
        "2. Субсидии возмещают недополученные доходы - в черновике: «правила о налогах»",
    ]


LONG = measure("Кот спит на окне, а пес лежит у двери. " * 20)


def test_mtld_drop():
    drop = mtld_drop(LONG, measure("Кот спит. Кот спит. " * 50))
    assert drop == pytest.approx(1 - 10.0 / LONG.mtld)


@pytest.mark.parametrize(
    "result",
    [
        measure("Кот спит. " * 5),
        replace(LONG, mtld=math.inf),
        replace(LONG, mtld=LONG.mtld * 2),
        LONG,
    ],
    ids=["short", "inf", "rise", "same"],
)
def test_mtld_no_drop(result):
    """Короткий текст, неопределенный MTLD и рост разнообразия - не падение"""
    assert mtld_drop(LONG, result) is None


def test_mtld_zero_source():
    assert mtld_drop(replace(LONG, mtld=0.0), LONG) is None
