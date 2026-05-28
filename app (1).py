"""
AI Loan Decision Assistant — Trilingual Streamlit MVP
Dissertation: AI-Based Credit Decision Assistant for Responsible Borrowing
in Digital Financial Services (Uzbekistan context)

Architecture:
  - Real step-by-step wizard via st.session_state (5 steps)
  - Results persist after interaction via session_state
  - Macro dataset loaded silently and cached
  - Plotly charts hidden in expanders
  - Three languages: English / Russian / Uzbek Latin
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ══════════════════════════════════════════════════════════════
# PAGE CONFIG — MUST be the very first Streamlit call
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="AI Loan Decision Assistant",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ══════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════
APP_DIR    = Path(__file__).resolve().parent
DATA_FILE  = APP_DIR / "data_fw.xlsx"
MAIN_SHEET = "Final_Monthly_ML_Dataset"

FEATURE_COLUMNS = [
    "policy_rate_pct", "inflation_yoy_pct", "cpi_mom_pct",
    "nominal_wage_monthly_approx", "real_wage_growth_pct",
    "real_policy_rate_pct", "debt_burden_indicator_pct",
]
REQUIRED_COLUMNS = [
    "date", "policy_rate_pct", "inflation_yoy_pct", "cpi_mom_pct",
    "nominal_wage_monthly_approx", "real_wage_growth_pct",
    "real_policy_rate_pct", "debt_burden_indicator_pct",
    "repayment_pressure_level",
]
LANG_OPTIONS = {"English": "en", "Русский": "ru", "O'zbekcha": "uz"}

# ══════════════════════════════════════════════════════════════
# TRANSLATIONS
# ══════════════════════════════════════════════════════════════
TR: dict[str, dict] = {

# ─── English ─────────────────────────────────────────────────
"en": {
    # hero / intro
    "hero_title":    "AI Loan Decision Assistant",
    "hero_sub":      "Check whether a loan may become difficult to repay before you take it.",
    "welcome_title": "What this tool does",
    "welcome_body":  "This tool helps you understand how a loan may affect your monthly budget over time. It considers your income, expenses, existing loan payments, salary day, payment day and economic conditions in Uzbekistan.",
    "welcome_prepare":"Before you start, please have ready:",
    "welcome_items": ["Your monthly net income", "Monthly essential and flexible expenses", "Existing loan payment amounts", "The loan amount and interest rate you are considering", "Your salary day and expected payment due day"],
    "welcome_disclaimer":"This is a research tool, not financial advice and not a credit score.",
    "btn_start":     "Start loan check →",
    # step labels
    "step0":"Welcome", "step1":"Loan details", "step2":"Monthly budget",
    "step3":"Personal situation", "step4":"Result",
    # navigation
    "btn_back":"← Back", "btn_next":"Next →", "btn_calc":"Calculate loan pressure",
    # step 1 — loan
    "s1_title":      "Step 1 · Loan details",
    "loan_amount":   "Loan amount (UZS)",
    "annual_interest":"Annual interest rate (%)",
    "loan_term":     "Loan term",
    "loan_start":    "Expected loan start month",
    "term_months_lbl":"months",
    "yr":            "year(s)",
    "est_payment":   "Estimated monthly payment",
    "est_total":     "Total repayable amount",
    # step 2 — budget
    "s2_title":      "Step 2 · Monthly budget",
    "monthly_income":    "Monthly net income (UZS)",
    "essential_exp":     "Essential monthly expenses (UZS)",
    "essential_exp_help":"Rent, utilities, food, transport — costs you cannot skip.",
    "flexible_exp":      "Flexible monthly expenses (UZS)",
    "flexible_exp_help": "Dining out, subscriptions, shopping — costs that could be reduced if needed.",
    "existing_pmts":     "Existing loan payments / month (UZS)",
    "existing_pmts_help":"Total of all loan instalments you already pay each month.",
    "existing_months":   "Remaining months on existing loans",
    "existing_months_help":"After this many months, existing loan payments will stop. Enter 0 if you have no existing loans.",
    "savings":           "Current savings / buffer (UZS)",
    "salary_day":        "Salary day of month",
    "payment_day":       "Loan payment due day of month",
    "budget_preview":    "Budget preview (month 1)",
    "bp_income":         "Net income",
    "bp_essential":      "Essential expenses",
    "bp_flexible":       "Flexible expenses",
    "bp_existing":       "Existing loan payments",
    "bp_new":            "New loan payment (est.)",
    "bp_left":           "Estimated money left",
    "warning_negative":  "⚠️ Budget looks negative already — the new loan payment may not be affordable at current income.",
    "warning_tight":     "⚠️ After all payments and expenses, very little money is left. Consider a smaller loan amount or longer term.",
    # step 3 — personal situation
    "s3_title":      "Step 3 · Personal situation",
    "q_salary_stable":"Is your salary stable or may it be delayed?",
    "q_sal_yes":     "Stable",
    "q_sal_no":      "May be delayed",
    "q_purpose":     "What is this loan for?",
    "q_purpose_opts":["Essential need (health, housing, education)",
                      "Business / investment",
                      "Consumer goods / electronics",
                      "Travel / entertainment",
                      "Paying off another existing loan",
                      "Other"],
    "q_penalties":   "Do you fully understand all loan fees and early-repayment penalties?",
    "q_pen_yes":     "Yes, fully",
    "q_pen_no":      "Not fully",
    "q_delay":       "If your salary is delayed 3 days, could you still make the loan payment?",
    "q_del_yes":     "Yes",
    "q_del_no":      "Not sure",
    "q_refi":        "Is this loan intended to pay off another existing loan?",
    "q_refi_yes":    "Yes",
    "q_refi_no":     "No",
    "q_savings_months":"How many months of loan payments could you cover from savings alone?",
    "s3_assumptions":"Income & expense projection",
    "proj_salary":   "How to project your salary over the loan term?",
    "proj_avg":      "Follow expected average salary growth",
    "proj_fixed":    "Use my own growth estimate",
    "proj_none":     "Assume no salary growth",
    "proj_pct":      "Your expected annual salary growth (%)",
    "proj_infl":     "Let expenses grow with expected price growth",
    "context_note":  "The calculation automatically considers expected price growth, average salary dynamics and refinancing-rate trends in Uzbekistan.",
    # result — main
    "s4_title":      "Your loan pressure result",
    "result_sub":    "Based on your inputs and economic conditions in Uzbekistan",
    "lbl_monthly_pmt":"Monthly loan payment",
    "lbl_pct_income": "Loan payment as % of income",
    "lbl_total_pressure":"Highest total loan pressure",
    "lbl_money_left": "Money left after all payments",
    "lbl_first_risky":"First risky month",
    # result boxes
    "r_low_title":    "✅ Loan pressure appears manageable",
    "r_low_body":     "Under the projected conditions, your monthly budget should be able to handle this loan for most of the term. Stay aware of income changes, price growth and payment timing.",
    "r_med_title":    "⚠️ Moderate loan pressure expected",
    "r_med_body":     "The loan appears manageable overall, but some months may be tight. Review the recommendations below and consider adjusting the loan terms.",
    "r_high_title":   "🔶 High loan pressure expected",
    "r_high_body":    "The projection suggests this loan may create high pressure on your monthly budget during the loan term. Consider the recommendations below before proceeding.",
    "r_crit_title":   "🔴 Critical loan pressure",
    "r_crit_body":    "This result suggests that the loan may be difficult to manage under the current budget conditions. You may consider reducing the amount, changing the term, or postponing the loan. This is not financial advice.",
    # burden months
    "dist_title":    "Loan pressure distribution over the term",
    "lbl_low_m":     "Low pressure months",
    "lbl_med_m":     "Medium pressure months",
    "lbl_high_m":    "High pressure months",
    "lbl_crit_m":    "Critical pressure months",
    # recommendations — structured
    "rec_sec_means":  "What this result means",
    "rec_sec_check":  "What to check before taking the loan",
    "rec_sec_reduce": "How to reduce loan pressure",
    "rec_sec_careful":"When to be extra careful",
    # check items
    "chk_payment_date":"Payment date comes before salary date — move the payment due date to after your salary arrives.",
    "chk_penalties":   "You are not fully aware of all loan fees and penalties — ask the lender for a complete cost breakdown before signing.",
    "chk_total":       "Understand the total repayable amount — not just the monthly payment.",
    "chk_buffer":      "Make sure you have at least 1–2 months of loan payments in savings before you sign.",
    # reduce items
    "red_amount":      "Reduce the loan amount to lower the monthly payment.",
    "red_term":        "Choose a longer loan term to spread the payments and reduce monthly pressure.",
    "red_flex":        "Temporarily reduce flexible expenses (dining, subscriptions, shopping) to free up budget.",
    "red_extra_loans": "Avoid taking on additional loans while this one is active.",
    # careful items
    "car_salary":      "Your salary may be delayed — keep at least 2 months of payments in an accessible savings account.",
    "car_timing":      "Payment is due before your salary arrives — this creates a timing risk each month.",
    "car_non_urgent":  "This loan is for a non-essential purpose — consider waiting until your financial position is stronger.",
    "car_refi":        "Taking a new loan to pay off an old one carries a risk of a debt cycle — explore restructuring with your lender first.",
    "car_low_income":  "Your projected income is below the expected average salary — the loan payment takes a high share of your budget.",
    "car_no_buffer":   "If salary is delayed, you may not be able to make the loan payment on time — increase your savings buffer before proceeding.",
    "car_macro":       "Expected economic conditions indicate elevated loan repayment pressure — consider a smaller loan or shorter term.",
    # means (by level)
    "means_low":    "Your monthly budget can likely cover this loan without major stress. The loan payment is a manageable share of your income.",
    "means_med":    "Some months may be tight. There is moderate pressure on your monthly budget — a few months could feel difficult.",
    "means_high":   "A significant portion of the loan term may create high pressure on your budget. The loan payment is a large share of your projected income.",
    "means_crit":   "The loan may be financially unsafe under current conditions. The monthly payment combined with expenses may exceed or severely limit your available budget.",
    # methodology expander
    "method_title": "How this result is calculated",
    "method_body":  """**Monthly loan payment** is estimated using the standard annuity (equal monthly payment) formula.

**Income and expenses** are projected month by month over the full loan term:
- Income grows according to expected average salary dynamics or your own estimate
- Essential and flexible expenses grow with expected price growth (CPI)
- Existing loan payments stop after the remaining months you specified

**Loan pressure score** is calculated each month based on:
- Payment-to-income ratio (PTI): how much of income goes to the new loan
- Total loan pressure: new loan + existing loans as % of income
- Monthly cash balance: money remaining after all payments and expenses
- Savings buffer: whether projected savings go negative
- Payment timing: whether payment is due before salary arrives
- Economic context: inflation, refinancing rate and salary trends in Uzbekistan

**Result grouping:**
- **Low** — score ≤ 1 (very manageable)
- **Medium** — score 2–3 (moderate pressure, some caution needed)
- **High** — score 4–6 (high pressure, reconsider terms)
- **Critical** — score > 6 (potentially unaffordable under current conditions)

This MVP uses rule-based scoring and data-driven simulation as part of an AI-assisted decision support concept. It does not make automated bank decisions or act as a credit score.""",
    # expander titles
    "exp_charts":    "View charts and monthly forecast",
    "exp_table":     "View detailed monthly simulation",
    "exp_macro":     "View economic context used internally",
    "exp_method":    "How this result is calculated",
    "chart_pti":     "Loan payment as % of income — month by month",
    "chart_cash":    "Money left after all payments — month by month (UZS)",
    "macro_note":    "These indicators are used internally. You do not need to understand them to use this tool.",
    "download_csv":  "Download monthly simulation (CSV)",
    # pressure labels
    "low":  "Low", "medium": "Medium", "high": "High", "critical": "Critical",
    # errors
    "err_income":    "Monthly income must be greater than zero.",
    "err_dataset":   "data_fw.xlsx not found. Place it in the same GitHub folder as app.py.",
    "err_forecast":  "Forecast could not be generated for the full loan term.",
    "n_a":           "N/A",
    "disclaimer":    "Research MVP for dissertation demonstration only. Not financial advice, not a credit score, not a bank decision. Does not approve or reject loan applications. The forecast is model-based and not an official economic forecast.",
},

# ─── Russian ─────────────────────────────────────────────────
"ru": {
    "hero_title":    "AI Loan Decision Assistant",
    "hero_sub":      "Проверьте, сможете ли вы выплачивать кредит, прежде чем его оформить.",
    "welcome_title": "Что делает этот инструмент",
    "welcome_body":  "Этот инструмент помогает понять, как кредит может повлиять на ваш ежемесячный бюджет со временем. Он учитывает доход, расходы, текущие выплаты, день зарплаты, день платежа и экономические условия в Узбекистане.",
    "welcome_prepare":"Перед началом подготовьте:",
    "welcome_items": ["Ваш ежемесячный чистый доход", "Обязательные и гибкие расходы в месяц", "Суммы текущих выплат по кредитам", "Сумму и процентную ставку рассматриваемого кредита", "День получения зарплаты и предполагаемый день платежа"],
    "welcome_disclaimer":"Это исследовательский инструмент, а не финансовый совет и не кредитный скоринг.",
    "btn_start":     "Начать проверку →",
    "step0":"Добро пожаловать","step1":"Кредит","step2":"Бюджет",
    "step3":"Ваша ситуация","step4":"Результат",
    "btn_back":"← Назад","btn_next":"Далее →","btn_calc":"Рассчитать нагрузку по кредиту",
    "s1_title":      "Шаг 1 · Данные кредита",
    "loan_amount":   "Сумма кредита (сум)",
    "annual_interest":"Годовая процентная ставка (%)",
    "loan_term":     "Срок кредита",
    "loan_start":    "Ожидаемый месяц начала кредита",
    "term_months_lbl":"месяцев",
    "yr":            "лет",
    "est_payment":   "Ориент. ежемесячный платёж",
    "est_total":     "Итоговая сумма к выплате",
    "s2_title":      "Шаг 2 · Ежемесячный бюджет",
    "monthly_income":    "Ежемесячный чистый доход (сум)",
    "essential_exp":     "Обязательные ежемесячные расходы (сум)",
    "essential_exp_help":"Аренда, коммунальные услуги, еда, транспорт — неизбежные расходы.",
    "flexible_exp":      "Гибкие ежемесячные расходы (сум)",
    "flexible_exp_help": "Кафе, подписки, шопинг — расходы, которые можно сократить при необходимости.",
    "existing_pmts":     "Текущие выплаты по кредитам / месяц (сум)",
    "existing_pmts_help":"Сумма всех ежемесячных выплат по действующим кредитам.",
    "existing_months":   "Оставшийся срок текущих кредитов (мес)",
    "existing_months_help":"Через столько месяцев прекратятся текущие выплаты. Введите 0, если нет действующих кредитов.",
    "savings":           "Текущие сбережения / буфер (сум)",
    "salary_day":        "День получения зарплаты",
    "payment_day":       "День платежа по кредиту",
    "budget_preview":    "Предварительный расчёт бюджета (месяц 1)",
    "bp_income":"Чистый доход","bp_essential":"Обязательные расходы",
    "bp_flexible":"Гибкие расходы","bp_existing":"Текущие выплаты",
    "bp_new":"Новый платёж по кредиту (ориент.)","bp_left":"Ориент. остаток",
    "warning_negative":"⚠️ Бюджет уже выходит в минус — новый платёж может быть недоступен при текущем доходе.",
    "warning_tight":"⚠️ После всех платежей и расходов остаётся очень мало. Рассмотрите уменьшение суммы или увеличение срока.",
    "s3_title":      "Шаг 3 · Ваша ситуация",
    "q_salary_stable":"Ваша зарплата стабильна или может задержаться?",
    "q_sal_yes":"Стабильная","q_sal_no":"Может задержаться",
    "q_purpose":     "Для чего нужен этот кредит?",
    "q_purpose_opts":["Острая необходимость (здоровье, жильё, учёба)",
                      "Бизнес / инвестиции",
                      "Потребительские товары / электроника",
                      "Путешествие / развлечения",
                      "Погашение другого кредита",
                      "Другое"],
    "q_penalties":   "Вы полностью понимаете все комиссии и условия досрочного погашения?",
    "q_pen_yes":"Да, полностью","q_pen_no":"Не полностью",
    "q_delay":       "Если зарплата задержится на 3 дня — сможете ли вы сделать платёж?",
    "q_del_yes":"Да","q_del_no":"Не уверен(а)",
    "q_refi":        "Этот кредит предназначен для погашения другого кредита?",
    "q_refi_yes":"Да","q_refi_no":"Нет",
    "q_savings_months":"Сколько месяцев платежей вы могли бы покрыть только из сбережений?",
    "s3_assumptions":"Прогноз доходов и расходов",
    "proj_salary":   "Как прогнозировать вашу зарплату за срок кредита?",
    "proj_avg":      "Следовать ожидаемой динамике средней зарплаты",
    "proj_fixed":    "Использовать моё предположение о росте",
    "proj_none":     "Считать, что зарплата не растёт",
    "proj_pct":      "Ожидаемый годовой рост зарплаты (%)",
    "proj_infl":     "Учитывать рост расходов из-за ожидаемой инфляции",
    "context_note":  "Расчёт автоматически учитывает ожидаемый рост цен, динамику средней зарплаты и тренды ставки рефинансирования в Узбекистане.",
    "s4_title":      "Результат по нагрузке кредита",
    "result_sub":    "На основе ваших данных и экономических условий в Узбекистане",
    "lbl_monthly_pmt":"Ежемесячный платёж",
    "lbl_pct_income": "Платёж как % от дохода",
    "lbl_total_pressure":"Максимальная нагрузка по кредиту",
    "lbl_money_left": "Остаток после всех платежей",
    "lbl_first_risky":"Первый рискованный месяц",
    "r_low_title":"✅ Нагрузка по кредиту выглядит управляемой",
    "r_low_body": "При прогнозируемых условиях ваш бюджет должен справляться с кредитом в большинстве месяцев. Следите за изменениями дохода, ростом цен и датой платежа.",
    "r_med_title":"⚠️ Ожидается умеренная нагрузка по кредиту",
    "r_med_body": "В целом управляемо, но некоторые месяцы могут быть напряжёнными. Ознакомьтесь с рекомендациями ниже.",
    "r_high_title":"🔶 Ожидается высокая нагрузка по кредиту",
    "r_high_body": "Прогноз показывает высокую нагрузку на ваш бюджет в течение срока кредита. Рассмотрите рекомендации ниже.",
    "r_crit_title":"🔴 Критическая нагрузка по кредиту",
    "r_crit_body": "Этот результат указывает на то, что кредит может быть сложно обслуживать при текущих условиях бюджета. Вы можете рассмотреть уменьшение суммы, изменение срока или перенос кредита. Это не финансовый совет.",
    "dist_title": "Распределение нагрузки за срок кредита",
    "lbl_low_m":"Месяцев низкой нагрузки","lbl_med_m":"Месяцев средней нагрузки",
    "lbl_high_m":"Месяцев высокой нагрузки","lbl_crit_m":"Месяцев критической нагрузки",
    "rec_sec_means":"Что означает этот результат",
    "rec_sec_check":"Что проверить перед оформлением кредита",
    "rec_sec_reduce":"Как снизить нагрузку по кредиту",
    "rec_sec_careful":"Когда стоит быть особенно осторожным",
    "chk_payment_date":"День платежа раньше дня зарплаты — перенесите дату платежа на день после зарплаты.",
    "chk_penalties":"Вы не знаете всех комиссий и штрафов — попросите кредитора предоставить полный расчёт стоимости.",
    "chk_total":"Уточните общую сумму к выплате, а не только ежемесячный платёж.",
    "chk_buffer":"Убедитесь, что у вас есть не менее 1–2 ежемесячных платежей в сбережениях до подписания.",
    "red_amount":"Уменьшите сумму кредита для снижения ежемесячного платежа.",
    "red_term":"Выберите более длительный срок, чтобы снизить ежемесячную нагрузку.",
    "red_flex":"Временно сократите гибкие расходы (кафе, подписки, шопинг) для высвобождения бюджета.",
    "red_extra_loans":"Не берите новые кредиты, пока этот активен.",
    "car_salary":"Зарплата может задержаться — держите не менее 2 ежемесячных платежей на доступном счёте.",
    "car_timing":"Платёж наступает до зарплаты — это создаёт ежемесячный риск по срокам.",
    "car_non_urgent":"Кредит на неострую нужду — рассмотрите возможность подождать до более сильной финансовой позиции.",
    "car_refi":"Новый кредит для погашения старого несёт риск долговой ловушки — сначала изучите реструктуризацию у кредитора.",
    "car_low_income":"Прогнозный доход ниже ожидаемой средней зарплаты — платёж занимает высокую долю бюджета.",
    "car_no_buffer":"При задержке зарплаты вы можете не успеть сделать платёж — увеличьте буфер перед оформлением.",
    "car_macro":"Ожидаемые экономические условия указывают на повышенную нагрузку — рассмотрите меньшую сумму или более короткий срок.",
    "means_low":  "Ваш бюджет, скорее всего, справится с этим кредитом без значительных трудностей.",
    "means_med":  "Некоторые месяцы могут быть напряжёнными. На бюджет оказывается умеренное давление.",
    "means_high": "Значительная часть срока может создавать высокую нагрузку. Платёж занимает большую долю прогнозного дохода.",
    "means_crit": "Кредит может быть финансово небезопасным при текущих условиях. Ежемесячный платёж в сочетании с расходами может серьёзно ограничить доступный бюджет.",
    "method_title":"Как рассчитывается результат",
    "method_body": """**Ежемесячный платёж** рассчитывается по стандартной аннуитетной формуле.

**Доходы и расходы** прогнозируются помесячно на весь срок кредита:
- Доход растёт согласно ожидаемой динамике средней зарплаты или вашему собственному предположению
- Обязательные и гибкие расходы растут с ожидаемой инфляцией (ИПЦ)
- Текущие выплаты по кредитам прекращаются через указанный вами оставшийся срок

**Оценка нагрузки** рассчитывается каждый месяц на основе:
- PTI: доля дохода, идущая на новый кредит
- Общая нагрузка: новый + старые кредиты как % дохода
- Ежемесячный баланс: остаток после всех платежей и расходов
- Буфер сбережений: не уходят ли сбережения в минус
- Тайминг платежа: наступает ли платёж до зарплаты
- Экономический контекст: инфляция, ставка рефинансирования, динамика зарплат

**Группировка результата:** Низкая / Средняя / Высокая / Критическая нагрузка

Этот MVP использует правилоориентированный скоринг и симуляцию на основе данных. Он не принимает банковских решений и не является кредитным скорингом.""",
    "exp_charts":"Показать графики и прогноз","exp_table":"Помесячная таблица симуляции",
    "exp_macro":"Экономический контекст (используется внутри)","exp_method":"Как рассчитывается результат",
    "chart_pti":"Платёж как % от дохода — по месяцам",
    "chart_cash":"Остаток после всех платежей — по месяцам (сум)",
    "macro_note":"Эти показатели используются внутри системы автоматически.",
    "download_csv":"Скачать симуляцию (CSV)",
    "low":"Низкая","medium":"Средняя","high":"Высокая","critical":"Критическая",
    "err_income":"Ежемесячный доход должен быть больше нуля.",
    "err_dataset":"Файл data_fw.xlsx не найден. Поместите его в ту же папку GitHub, что и app.py.",
    "err_forecast":"Не удалось построить прогноз на весь срок кредита.",
    "n_a":"Н/Д",
    "disclaimer":"Research MVP создан только для демонстрации в диссертации. Не финансовый совет, не кредитный скоринг, не банковское решение. Не одобряет и не отклоняет заявки на кредит.",
},

# ─── Uzbek Latin ─────────────────────────────────────────────
"uz": {
    "hero_title":    "AI Loan Decision Assistant",
    "hero_sub":      "Kreditni rasmiylashtirishdan oldin uni to'lash qiyin bo'lmasligini tekshiring.",
    "welcome_title": "Bu vosita nima qiladi",
    "welcome_body":  "Bu vosita kreditning oylik byudjetingizga vaqt o'tishi bilan qanday ta'sir qilishini tushunishga yordam beradi. U daromad, xarajatlar, mavjud kredit to'lovlari, ish haqi va to'lov kunlarini va O'zbekistondagi iqtisodiy sharoitlarni hisobga oladi.",
    "welcome_prepare":"Boshlashdan oldin quyidagilarni tayyorlang:",
    "welcome_items": ["Oylik sof daromadingiz", "Oylik majburiy va moslashuvchan xarajatlar", "Mavjud kredit to'lovlari summasi", "Ko'rib chiqilayotgan kredit miqdori va foiz stavkasi", "Ish haqi kuni va kutilayotgan to'lov muddati kuni"],
    "welcome_disclaimer":"Bu tadqiqot vositasi, moliyaviy maslahat yoki kredit skoringi emas.",
    "btn_start":     "Tekshirishni boshlash →",
    "step0":"Xush kelibsiz","step1":"Kredit","step2":"Byudjet",
    "step3":"Vaziyatingiz","step4":"Natija",
    "btn_back":"← Orqaga","btn_next":"Keyingi →","btn_calc":"Kredit yuklamasini hisoblash",
    "s1_title":      "1-qadam · Kredit ma'lumotlari",
    "loan_amount":   "Kredit miqdori (so'm)",
    "annual_interest":"Yillik foiz stavkasi (%)",
    "loan_term":     "Kredit muddati",
    "loan_start":    "Kredit boshlanish oyi",
    "term_months_lbl":"oy",
    "yr":            "yil",
    "est_payment":   "Taxm. oylik to'lov",
    "est_total":     "Jami to'lanadigan summa",
    "s2_title":      "2-qadam · Oylik byudjet",
    "monthly_income":    "Oylik sof daromad (so'm)",
    "essential_exp":     "Majburiy oylik xarajatlar (so'm)",
    "essential_exp_help":"Ijara, kommunal xizmatlar, oziq-ovqat, transport — o'tkazib bo'lmaydigan xarajatlar.",
    "flexible_exp":      "Moslashuvchan oylik xarajatlar (so'm)",
    "flexible_exp_help": "Kafe, obunalar, xarid — kerak bo'lsa kamaytirilishi mumkin bo'lgan xarajatlar.",
    "existing_pmts":     "Mavjud kredit to'lovlari / oy (so'm)",
    "existing_pmts_help":"Hozir har oyda to'layotgan barcha kredit to'lovlarining jami.",
    "existing_months":   "Mavjud kreditlarning qolgan muddati (oy)",
    "existing_months_help":"Shu oylar o'tgach, mavjud kredit to'lovlari to'xtaydi. Mavjud kredit yo'q bo'lsa 0 kiriting.",
    "savings":           "Joriy jamg'arma / bufer (so'm)",
    "salary_day":        "Ish haqi keladigan kun",
    "payment_day":       "Kredit to'lovi muddati kuni",
    "budget_preview":    "Byudjet oldindan ko'rish (1-oy)",
    "bp_income":"Sof daromad","bp_essential":"Majburiy xarajatlar",
    "bp_flexible":"Moslashuvchan xarajatlar","bp_existing":"Mavjud kredit to'lovlari",
    "bp_new":"Yangi kredit to'lovi (taxm.)","bp_left":"Taxm. qoldiq",
    "warning_negative":"⚠️ Byudjet allaqachon manfiy ko'rinadi — joriy daromad bilan yangi to'lov mumkin bo'lmasligi mumkin.",
    "warning_tight":"⚠️ Barcha to'lovlar va xarajatlardan so'ng juda kam qoladi. Kichikroq miqdor yoki uzoqroq muddatni ko'rib chiqing.",
    "s3_title":      "3-qadam · Vaziyatingiz",
    "q_salary_stable":"Ish haqingiz barqarormi yoki kechikishi mumkinmi?",
    "q_sal_yes":"Barqaror","q_sal_no":"Kechikishi mumkin",
    "q_purpose":     "Bu kredit nima uchun kerak?",
    "q_purpose_opts":["Shoshilinch ehtiyoj (sog'liq, uy-joy, ta'lim)",
                      "Biznes / investitsiya",
                      "Iste'mol tovarlari / elektronika",
                      "Sayohat / ko'ngil ochar",
                      "Boshqa kreditni to'lash uchun",
                      "Boshqa"],
    "q_penalties":   "Barcha kredit to'lovlari va muddatidan oldin to'lash shartlarini to'liq bilasizmi?",
    "q_pen_yes":"Ha, to'liq","q_pen_no":"To'liq emas",
    "q_delay":       "Ish haqi 3 kun kechiksa, kredit to'lovini amalga oshira olasizmi?",
    "q_del_yes":"Ha","q_del_no":"Ishonchim yo'q",
    "q_refi":        "Bu kredit boshqa mavjud kreditni to'lash uchunmi?",
    "q_refi_yes":"Ha","q_refi_no":"Yo'q",
    "q_savings_months":"Faqat jamg'armadan necha oylik kredit to'lovini qoplaya olasiz?",
    "s3_assumptions":"Daromad va xarajat prognozi",
    "proj_salary":   "Kredit muddati davomida ish haqingizni qanday prognoz qilish kerak?",
    "proj_avg":      "Kutilayotgan o'rtacha ish haqi dinamikasiga ergashsin",
    "proj_fixed":    "Mening shaxsiy taxminimdan foydalanish",
    "proj_none":     "Ish haqi o'smaydi deb hisoblash",
    "proj_pct":      "Kutilayotgan yillik ish haqi o'sishi (%)",
    "proj_infl":     "Xarajatlar kutilayotgan narx o'sishi bilan o'ssin",
    "context_note":  "Hisob-kitob O'zbekistondagi kutilayotgan narx o'sishi, o'rtacha ish haqi dinamikasi va qayta moliyalash stavkasi trendlarini avtomatik hisobga oladi.",
    "s4_title":      "Kredit yuklamasi natijasi",
    "result_sub":    "Kiritilgan ma'lumotlar va O'zbekistondagi iqtisodiy sharoitlar asosida",
    "lbl_monthly_pmt":"Oylik kredit to'lovi",
    "lbl_pct_income": "Daromadning necha % i to'lovga ketadi",
    "lbl_total_pressure":"Eng yuqori umumiy kredit yuklamasi",
    "lbl_money_left": "Barcha to'lovlardan keyingi qoldiq",
    "lbl_first_risky":"Birinchi xavfli oy",
    "r_low_title":"✅ Kredit yuklamasi boshqariladigan ko'rinadi",
    "r_low_body": "Prognoz qilingan sharoitlarda byudjetingiz aksariyat oylarda bu kreditni ko'tara olishi kerak.",
    "r_med_title":"⚠️ O'rtacha kredit yuklamasi kutilmoqda",
    "r_med_body": "Umuman boshqarilishi mumkin, ammo ayrim oylar qiyin bo'lishi mumkin. Quyidagi tavsiyalarni ko'rib chiqing.",
    "r_high_title":"🔶 Yuqori kredit yuklamasi kutilmoqda",
    "r_high_body": "Prognoz kredit muddati davomida byudjetingizga yuqori bosim ko'rsatishini bildiradi.",
    "r_crit_title":"🔴 Kritik kredit yuklamasi",
    "r_crit_body": "Bu natija kreditni joriy byudjet sharoitida boshqarish qiyin bo'lishi mumkinligini ko'rsatadi. Miqdorni kamaytirish, muddatni o'zgartirish yoki kreditni kechiktirishni ko'rib chiqishingiz mumkin. Bu moliyaviy maslahat emas.",
    "dist_title": "Kredit muddati bo'yicha yuklama taqsimoti",
    "lbl_low_m":"Past yuklamali oylar","lbl_med_m":"O'rtacha yuklamali oylar",
    "lbl_high_m":"Yuqori yuklamali oylar","lbl_crit_m":"Kritik yuklamali oylar",
    "rec_sec_means":"Bu natija nima anglatadi",
    "rec_sec_check":"Kreditni olishdan oldin nima tekshirish kerak",
    "rec_sec_reduce":"Kredit yuklamasini qanday kamaytirish mumkin",
    "rec_sec_careful":"Qachon ehtiyot bo'lish kerak",
    "chk_payment_date":"To'lov kuni ish haqi kunidan oldin — to'lov muddatini ish haqidan keyinga ko'chiring.",
    "chk_penalties":"Barcha to'lovlar va jarimalarni bilmaysiz — imzolashdan oldin kreditordan to'liq xarajat hisob-kitobini so'rang.",
    "chk_total":"Faqat oylik to'lovni emas, balki jami to'lanadigan summani ham bilib oling.",
    "chk_buffer":"Imzolashdan oldin kamida 1–2 oylik to'lov miqdori jamg'armada borligiga ishonch hosil qiling.",
    "red_amount":"Oylik to'lovni kamaytirish uchun kredit miqdorini kamaytiring.",
    "red_term":"Oylik yuklamani kamaytirish uchun uzoqroq muddatni tanlang.",
    "red_flex":"Byudjetni bo'shatish uchun moslashuvchan xarajatlarni (kafe, obunalar, xarid) vaqtincha kamaytiring.",
    "red_extra_loans":"Bu kredit faol bo'lganda yangi kreditlar olmang.",
    "car_salary":"Ish haqi kechikishi mumkin — kamida 2 oylik to'lovni oson kirib bo'ladigan hisobda saqlang.",
    "car_timing":"To'lov ish haqidan oldin keladi — bu har oy muddat xavfini yaratadi.",
    "car_non_urgent":"Kredit shoshilinch bo'lmagan maqsad uchun — moliyaviy holat yaxshilangunga qadar kutishni ko'rib chiqing.",
    "car_refi":"Eski kreditni to'lash uchun yangi kredit — qarz tuzoqchasi xavfi. Avval kreditor bilan qayta tuzishni o'rganing.",
    "car_low_income":"Prognoz daromad kutilayotgan o'rtacha ish haqidan past — to'lov byudjetning katta qismini egallaydi.",
    "car_no_buffer":"Ish haqi kechiksa, to'lovni o'z vaqtida amalga oshira olmasligingiz mumkin — oldin buferni oshiring.",
    "car_macro":"Kutilayotgan iqtisodiy sharoitlar yuqori yuklamani ko'rsatadi — kichikroq miqdor yoki qisqaroq muddatni ko'rib chiqing.",
    "means_low":  "Byudjetingiz bu kreditni katta qiyinchliklarsiz ko'tara oladi.",
    "means_med":  "Ayrim oylar qiyin bo'lishi mumkin. Byudjetga o'rtacha bosim mavjud.",
    "means_high": "Muddatning muhim qismi byudjetga yuqori bosim yaratishi mumkin. To'lov prognoz daromadining katta qismini egallaydi.",
    "means_crit": "Kredit joriy sharoitlarda moliyaviy jihatdan xavfli bo'lishi mumkin. Oylik to'lov xarajatlar bilan birgalikda mavjud byudjetni jiddiy cheklashi mumkin.",
    "method_title":"Natija qanday hisoblanadi",
    "method_body": """**Oylik to'lov** standart annuitet (teng oylik to'lov) formulasi yordamida hisoblanadi.

**Daromad va xarajatlar** kredit muddati davomida oyma-oy prognoz qilinadi:
- Daromad kutilayotgan o'rtacha ish haqi dinamikasi yoki shaxsiy taxminingizga ko'ra o'sadi
- Majburiy va moslashuvchan xarajatlar kutilayotgan narx o'sishi (ИПЦ) bilan o'sadi
- Mavjud kredit to'lovlari ko'rsatilgan qolgan muddat o'tgach to'xtaydi

**Yuklama bahosi** har oy quyidagilarga asoslanadi:**
- PTI: daromadning yangi kreditga ketadigan ulushi
- Umumiy yuklama: yangi + eski kreditlar daromadning % sifatida
- Oylik balans: barcha to'lovlar va xarajatlardan keyingi qoldiq
- Iqtisodiy kontekst: inflyatsiya, qayta moliyalash stavkasi, ish haqi tendensiyalari

**Natija guruhi:** Past / O'rtacha / Yuqori / Kritik yuklama

Bu MVP qoidalarga asoslangan skoring va ma'lumotlarga asoslangan simulyatsiyadan foydalanadi. Bank qarorlarini qabul qilmaydi va kredit skoringi emas.""",
    "exp_charts":"Grafiklar va prognozni ko'rish","exp_table":"Oyma-oy simulyatsiya jadvalini ko'rish",
    "exp_macro":"Ichki ishlatilgan iqtisodiy kontekst","exp_method":"Natija qanday hisoblanadi",
    "chart_pti":"Daromadning necha % i to'lovga ketadi — oylar bo'yicha",
    "chart_cash":"Barcha to'lovlardan keyingi qoldiq — oylar bo'yicha (so'm)",
    "macro_note":"Bu ko'rsatkichlar tizim tomonidan avtomatik ishlatiladi.",
    "download_csv":"Simulyatsiya CSV yuklab olish",
    "low":"Past","medium":"O'rtacha","high":"Yuqori","critical":"Kritik",
    "err_income":"Oylik daromad noldan katta bo'lishi kerak.",
    "err_dataset":"data_fw.xlsx fayli topilmadi. Uni app.py bilan bir xil GitHub papkasiga joylashtiring.",
    "err_forecast":"Kredit muddatining to'liq prognozi tuzilmadi.",
    "n_a":"Ma'lum emas",
    "disclaimer":"Bu MVP faqat dissertatsiya namoyishi uchun yaratilgan. Moliyaviy maslahat, kredit skoringi yoki bank qarori emas.",
},
}  # end TR

# ══════════════════════════════════════════════════════════════
# CSS
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
.main>.block-container{max-width:980px;padding-top:.6rem;padding-bottom:3rem;}
/* Hero */
.hero{background:linear-gradient(135deg,#1d4ed8 0%,#2563eb 55%,#60a5fa 100%);
  border-radius:20px;padding:24px 30px;color:#fff;margin-bottom:14px;}
.hero h1{font-size:1.7rem;font-weight:850;margin:0 0 5px;letter-spacing:-.04em;}
.hero p{margin:0;opacity:.92;font-size:.94rem;}
/* Welcome card */
.welcome-card{background:#fff;border:1px solid #dbeafe;border-radius:18px;
  padding:22px 26px;box-shadow:0 3px 14px rgba(15,23,42,.06);margin-bottom:14px;}
/* Result boxes */
.rbox-low {background:#ecfdf5;border:1.5px solid #6ee7b7;border-radius:16px;padding:18px 22px;color:#065f46;margin-bottom:12px;}
.rbox-med {background:#fffbeb;border:1.5px solid #fcd34d;border-radius:16px;padding:18px 22px;color:#92400e;margin-bottom:12px;}
.rbox-high{background:#fff7ed;border:1.5px solid #fdba74;border-radius:16px;padding:18px 22px;color:#c2410c;margin-bottom:12px;}
.rbox-crit{background:#fef2f2;border:1.5px solid #fca5a5;border-radius:16px;padding:18px 22px;color:#991b1b;margin-bottom:12px;}
/* Soft cards */
.soft-card{background:#fff;border:1px solid #e2e8f0;border-radius:14px;
  padding:14px 18px;box-shadow:0 2px 10px rgba(15,23,42,.04);}
.metric-label{color:#64748b;font-size:.79rem;font-weight:650;margin-bottom:3px;}
.metric-value{color:#0f172a;font-size:1.18rem;font-weight:850;letter-spacing:-.03em;}
/* Pressure pills */
.pill-low  {display:inline-block;padding:4px 12px;border-radius:999px;font-weight:800;font-size:.83rem;background:#ecfdf5;color:#047857;border:1px solid #6ee7b7;}
.pill-med  {display:inline-block;padding:4px 12px;border-radius:999px;font-weight:800;font-size:.83rem;background:#fffbeb;color:#b45309;border:1px solid #fcd34d;}
.pill-high {display:inline-block;padding:4px 12px;border-radius:999px;font-weight:800;font-size:.83rem;background:#fff7ed;color:#c2410c;border:1px solid #fdba74;}
.pill-crit {display:inline-block;padding:4px 12px;border-radius:999px;font-weight:800;font-size:.83rem;background:#fef2f2;color:#991b1b;border:1px solid #fca5a5;}
/* Step wizard bar */
.wiz-bar{display:flex;gap:0;margin-bottom:20px;border-radius:12px;overflow:hidden;border:1px solid #e2e8f0;}
.wiz-item{flex:1;padding:10px 4px;text-align:center;font-size:.74rem;font-weight:700;
  background:#f8fafc;color:#94a3b8;border-right:1px solid #e2e8f0;}
.wiz-item:last-child{border-right:none;}
.wiz-done{background:#dbeafe;color:#1d4ed8;}
.wiz-active{background:#2563eb;color:#fff;}
/* Format hint under inputs */
.fmt{font-size:.76rem;color:#2563eb;font-weight:600;margin-top:-8px;margin-bottom:6px;font-family:monospace;min-height:16px;}
/* Budget preview */
.bp-row{display:flex;justify-content:space-between;padding:6px 0;
  border-bottom:1px solid #f1f5f9;font-size:.86rem;}
.bp-row:last-child{border-bottom:none;font-weight:800;font-size:.92rem;}
.bp-lbl{color:#475569;}
.bp-val{font-weight:700;font-family:monospace;color:#0f172a;}
.bp-neg{color:#b91c1c !important;}
.bp-blue{color:#2563eb;}
/* Info box */
.info-box{background:#eff6ff;border:1px solid #bfdbfe;border-radius:12px;
  padding:11px 15px;color:#1e3a8a;margin-bottom:10px;font-size:.9rem;}
/* Warning box */
.warn-box{background:#fef9c3;border:1px solid #fde047;border-radius:12px;
  padding:11px 15px;color:#713f12;margin-bottom:10px;font-size:.9rem;}
/* Rec sections */
.rec-sec{font-size:.82rem;font-weight:800;text-transform:uppercase;
  letter-spacing:.07em;color:#64748b;margin:14px 0 5px;}
/* Disclaimer */
.disclaimer{background:#f8fafc;border:1px dashed #cbd5e1;border-radius:12px;
  padding:11px 15px;font-size:.78rem;color:#475569;margin-top:1.2rem;}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# SESSION STATE INIT
# ══════════════════════════════════════════════════════════════
def ss(key, default):
    if key not in st.session_state:
        st.session_state[key] = default

ss("step", 0)             # current wizard step 0–4
ss("sim_done", False)     # whether simulation has run
ss("sim_result", None)    # simulation output dict
ss("lang", "en")

# ══════════════════════════════════════════════════════════════
# LANGUAGE SELECTOR — always visible at top
# ══════════════════════════════════════════════════════════════
lc, _ = st.columns([2, 8])
with lc:
    sel_lang = st.selectbox("🌐", list(LANG_OPTIONS.keys()),
                            index=list(LANG_OPTIONS.values()).index(st.session_state["lang"]),
                            label_visibility="collapsed",
                            key="lang_selector")
LANG: str = LANG_OPTIONS[sel_lang]
st.session_state["lang"] = LANG

def t(key: str) -> str:
    return TR.get(LANG, TR["en"]).get(key, TR["en"].get(key, key))

def pressure_pill(level: str) -> str:
    cls = {"Low":"pill-low","Medium":"pill-med","High":"pill-high","Critical":"pill-crit"}.get(level,"pill-med")
    lbl = {"Low":t("low"),"Medium":t("medium"),"High":t("high"),"Critical":t("critical")}.get(level, level)
    return f'<span class="{cls}">{lbl}</span>'

# ══════════════════════════════════════════════════════════════
# HERO
# ══════════════════════════════════════════════════════════════
st.markdown(f"""
<div class="hero">
  <h1>💳 {t('hero_title')}</h1>
  <p>{t('hero_sub')}</p>
</div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════
def fmt_uzs(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:,.0f}".replace(",", " ") + " UZS"

def fmt_hint(v: float) -> str:
    return f"{v:,.0f}".replace(",", " ") + " UZS" if v > 0 else ""

def fmt_pct(v, d: int = 1) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:.{d}f}%"

def annuity(principal: float, annual_rate_pct: float, months: int) -> float:
    if principal <= 0 or months <= 0:
        return 0.0
    r = annual_rate_pct / 100 / 12
    if r == 0:
        return principal / months
    return principal * r * (1 + r) ** months / ((1 + r) ** months - 1)

def simple_metric(label: str, value: str) -> None:
    st.markdown(f"""
<div class="soft-card">
  <div class="metric-label">{label}</div>
  <div class="metric-value">{value}</div>
</div>""", unsafe_allow_html=True)

def wizard_bar(active: int) -> str:
    labels = [t("step0"),t("step1"),t("step2"),t("step3"),t("step4")]
    html   = '<div class="wiz-bar">'
    for i, lbl in enumerate(labels):
        if i < active:    cls = "wiz-item wiz-done"
        elif i == active: cls = "wiz-item wiz-active"
        else:             cls = "wiz-item"
        prefix = "✓ " if i < active else ""
        html += f'<div class="{cls}">{prefix}{lbl}</div>'
    html += '</div>'
    return html

# ══════════════════════════════════════════════════════════════
# DATA LOADING — silent, cached
# ══════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_macro_dataset() -> pd.DataFrame:
    if not DATA_FILE.exists():
        raise FileNotFoundError(t("err_dataset"))
    xls   = pd.ExcelFile(DATA_FILE)
    sheet = MAIN_SHEET if MAIN_SHEET in xls.sheet_names else xls.sheet_names[0]
    df    = pd.read_excel(DATA_FILE, sheet_name=sheet)
    df.columns = (df.columns.astype(str).str.strip()
                  .str.replace(" ","_",regex=False).str.replace("-","_",regex=False))
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")
    df = df.dropna(how="all").copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["repayment_pressure_level"] = df["repayment_pressure_level"].astype(str).str.strip()
    df = df[df["repayment_pressure_level"].isin(["Low","Medium","High"])].copy()
    if "year"  not in df.columns: df["year"]  = df["date"].dt.year
    if "month" not in df.columns: df["month"] = df["date"].dt.month
    return df.reset_index(drop=True)

try:
    macro_df = load_macro_dataset()
except Exception as exc:
    st.error(str(exc))
    st.stop()

# ══════════════════════════════════════════════════════════════
# MACRO PRESSURE CLASSIFIER
# ══════════════════════════════════════════════════════════════
def classify_macro_pressure(row) -> str:
    inf  = float(row.get("inflation_yoy_pct",  0))
    rwg  = float(row.get("real_wage_growth_pct", 0))
    rpr  = float(row.get("real_policy_rate_pct", 0))
    if inf  > 11.95:  return "High"
    if rwg  > 10.28:  return "Low"
    if rpr  <= -0.35: return "High"
    if inf  <= 6.62:  return "Low"
    return "Medium"

# ══════════════════════════════════════════════════════════════
# MACRO FORECAST (cached by key params)
# ══════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def build_macro_forecast(start_date_str: str, horizon_months: int) -> pd.DataFrame:
    df = macro_df   # captured from module scope (hashable workaround)

    def damped(series: pd.Series, h: int, lo=None, hi=None) -> np.ndarray:
        clean = pd.Series(series).astype(float).dropna().reset_index(drop=True)
        if clean.empty: return np.zeros(h)
        window = clean.tail(min(36, len(clean))).reset_index(drop=True)
        last   = float(window.iloc[-1])
        slope  = 0.0
        if len(window) >= 6:
            try: slope, _ = np.polyfit(np.arange(len(window)), window.values, 1)
            except Exception: pass
        slope *= 0.35
        fc = np.array([last + slope*(i+1) for i in range(h)], dtype=float)
        if lo is not None: fc = np.maximum(fc, lo)
        if hi is not None: fc = np.minimum(fc, hi)
        return fc

    def sal_forecast(series: pd.Series, h: int) -> np.ndarray:
        clean = pd.Series(series).astype(float).dropna().reset_index(drop=True)
        if clean.empty: return np.ones(h)*5_000_000
        growth = clean.pct_change().tail(24).replace([np.inf,-np.inf],np.nan).dropna()
        mg  = float(np.clip(growth.median() if not growth.empty else 0.005, 0.001, 0.018))
        cur = float(clean.iloc[-1])
        out: list[float] = []
        for _ in range(h):
            cur *= (1+mg); out.append(cur)
        return np.array(out)

    start = pd.to_datetime(start_date_str).to_period("M").to_timestamp()
    end   = start + pd.DateOffset(months=horizon_months-1)
    last  = df["date"].max().to_period("M").to_timestamp()

    future_frames: list[pd.DataFrame] = []
    if end > last:
        fs  = last + pd.DateOffset(months=1)
        fdt = pd.date_range(start=fs, end=end, freq="MS")
        fh  = len(fdt)
        fut = pd.DataFrame({"date": fdt})
        fut["policy_rate_pct"]             = damped(df["policy_rate_pct"],             fh, lo=0, hi=40)
        fut["inflation_yoy_pct"]           = damped(df["inflation_yoy_pct"],           fh, lo=0, hi=50)
        fut["cpi_mom_pct"]                 = damped(df["cpi_mom_pct"],                 fh, lo=-5,hi=10)
        fut["nominal_wage_monthly_approx"] = sal_forecast(df["nominal_wage_monthly_approx"], fh)
        fut["debt_burden_indicator_pct"]   = damped(df["debt_burden_indicator_pct"],   fh, lo=0, hi=100)
        future_frames.append(fut)

    hist = df[["date","policy_rate_pct","inflation_yoy_pct","cpi_mom_pct",
               "nominal_wage_monthly_approx","debt_burden_indicator_pct"]].copy()
    combined = pd.concat([hist]+future_frames, ignore_index=True).sort_values("date")

    combined["nominal_wage_yoy_growth_pct"] = combined["nominal_wage_monthly_approx"].pct_change(12)*100
    combined["real_wage_growth_pct"] = combined["nominal_wage_yoy_growth_pct"] - combined["inflation_yoy_pct"]
    combined["real_policy_rate_pct"] = combined["policy_rate_pct"] - combined["inflation_yoy_pct"]
    last_rwg = float(df["real_wage_growth_pct"].dropna().iloc[-1])
    combined["real_wage_growth_pct"] = combined["real_wage_growth_pct"].fillna(last_rwg)
    combined["real_policy_rate_pct"] = combined["real_policy_rate_pct"].fillna(
        combined["policy_rate_pct"] - combined["inflation_yoy_pct"])
    combined["predicted_macro_pressure"] = combined.apply(classify_macro_pressure, axis=1)

    fc = combined[(combined["date"]>=start)&(combined["date"]<=end)].copy()
    fc = fc.head(horizon_months).reset_index(drop=True)
    fc["loan_month"] = np.arange(1, len(fc)+1)
    return fc

# ══════════════════════════════════════════════════════════════
# USER INPUT DATACLASS
# ══════════════════════════════════════════════════════════════
@dataclass
class UserInput:
    loan_amount: float
    annual_interest_pct: float
    loan_term_months: int
    monthly_income: float
    essential_exp: float
    flexible_exp: float
    existing_pmts: float
    existing_months: int          # NEW — stops after this many months
    savings: float
    salary_day: int
    payment_day: int
    loan_start_str: str
    proj_mode: str                # "avg" | "fixed" | "none"
    proj_growth_pct: float
    exp_grow_infl: bool
    salary_stable: bool
    loan_purpose: str
    knows_penalties: bool
    can_pay_if_delayed: bool
    is_refi: bool
    savings_cover_months: int

# ══════════════════════════════════════════════════════════════
# SIMULATION
# ══════════════════════════════════════════════════════════════
def simulate(user: UserInput, macro_fc: pd.DataFrame) -> dict:
    mp           = annuity(user.loan_amount, user.annual_interest_pct, user.loan_term_months)
    proj_inc     = float(user.monthly_income)
    proj_ess     = float(user.essential_exp)
    proj_flex    = float(user.flexible_exp)
    proj_balance = float(user.savings)
    prev_avg_sal = float(macro_fc["nominal_wage_monthly_approx"].iloc[0])
    fixed_growth = (1 + user.proj_growth_pct/100)**(1/12) - 1
    rows: list[dict] = []

    for _, row in macro_fc.iterrows():
        lm = int(row["loan_month"])
        if lm > 1:
            if user.proj_mode == "avg":
                cur_avg = float(row["nominal_wage_monthly_approx"])
                g = float(np.clip((cur_avg/prev_avg_sal-1) if prev_avg_sal>0 else 0, -0.02, 0.03))
                proj_inc *= (1+g); prev_avg_sal = cur_avg
            elif user.proj_mode == "fixed":
                proj_inc *= (1+fixed_growth)
            if user.exp_grow_infl:
                cpi_m = float(np.clip(float(row["cpi_mom_pct"])/100, -0.03, 0.05))
                proj_ess  *= (1+cpi_m)
                proj_flex *= (1+cpi_m)

        # existing loans stop after user.existing_months
        active_existing = user.existing_pmts if lm <= user.existing_months else 0.0

        total_exp = proj_ess + proj_flex
        pti   = mp / proj_inc if proj_inc > 0 else np.nan
        tdb   = (mp + active_existing) / proj_inc if proj_inc > 0 else np.nan
        cash  = proj_inc - total_exp - active_existing - mp
        proj_balance += cash
        avg_sal      = float(row["nominal_wage_monthly_approx"])
        inc_vs_avg   = proj_inc/avg_sal if avg_sal>0 else 1.0
        pay_b4_sal   = user.payment_day < user.salary_day
        macro_p      = row["predicted_macro_pressure"]

        score = 0; rk: list[str] = []
        if not np.isnan(pti):
            if pti>=0.40: score+=3; rk.append("pti_high")
            elif pti>=0.25: score+=1; rk.append("pti_mod")
        if not np.isnan(tdb):
            if tdb>=0.50: score+=3; rk.append("tdb_high")
            elif tdb>=0.35: score+=1; rk.append("tdb_mod")
        if cash<0: score+=3; rk.append("cash_neg")
        elif proj_inc>0 and cash<proj_inc*0.10: score+=1; rk.append("cash_low")
        if proj_balance<0: score+=1; rk.append("balance_neg")
        if inc_vs_avg<0.80: score+=1; rk.append("inc_below_avg")
        if pay_b4_sal: score+=1; rk.append("timing")
        if macro_p=="High": score+=2; rk.append("macro_high")
        elif macro_p=="Medium": score+=1; rk.append("macro_med")
        if float(row["inflation_yoy_pct"])>=12: score+=1; rk.append("infl_high")
        if proj_inc>0 and proj_flex/proj_inc>0.20: score+=1; rk.append("flex_high")

        if score<=1: burden="Low"
        elif score<=3: burden="Medium"
        elif score<=6: burden="High"
        else: burden="Critical"

        rows.append({
            "date": row["date"], "loan_month": lm,
            "monthly_payment": mp,
            "projected_income": proj_inc,
            "projected_essential_exp": proj_ess,
            "projected_flexible_exp": proj_flex,
            "active_existing_pmts": active_existing,
            "payment_to_income_pct": pti*100 if not np.isnan(pti) else np.nan,
            "total_loan_pressure_pct": tdb*100 if not np.isnan(tdb) else np.nan,
            "monthly_cash_after_pmts": cash,
            "projected_balance": proj_balance,
            "expected_inflation_pct": row["inflation_yoy_pct"],
            "expected_rate_pct": row["policy_rate_pct"],
            "expected_avg_salary": avg_sal,
            "macro_pressure": macro_p,
            "pressure_score": score,
            "loan_pressure_level": burden,
            "reason_keys": rk,
        })

    sim  = pd.DataFrame(rows)
    n    = len(sim)
    low  = int((sim["loan_pressure_level"]=="Low").sum())
    med  = int((sim["loan_pressure_level"]=="Medium").sum())
    high = int((sim["loan_pressure_level"]=="High").sum())
    crit = int((sim["loan_pressure_level"]=="Critical").sum())
    hs   = (high+crit)/n if n else 0
    cs   = crit/n if n else 0
    mc   = float(sim["monthly_cash_after_pmts"].min())
    mb   = float(sim["projected_balance"].min())

    fhm_s = sim[sim["loan_pressure_level"].isin(["High","Critical"])]["loan_month"]
    first_risky: int|None = int(fhm_s.min()) if len(fhm_s)>0 else None

    if cs>=0.15 or (crit>0 and mc<0) or mb<-user.monthly_income:
        result="Critical"
    elif hs>=0.30 or mc<0 or mb<0:
        result="High"
    elif high>0 or (med/n>=0.50 if n else False):
        result="Medium"
    else:
        result="Low"

    return {
        "sim": sim,
        "monthly_payment":   round(mp, 2),
        "total_repayable":   round(mp*user.loan_term_months, 2),
        "low_months":   low, "medium_months": med,
        "high_months":  high, "critical_months": crit,
        "avg_pti_pct":  round(float(sim["payment_to_income_pct"].mean()), 2),
        "max_pressure_pct": round(float(sim["total_loan_pressure_pct"].max()), 2),
        "min_cash":     round(mc, 2),
        "first_risky":  first_risky,
        "result":       result,
        "macro_fc":     macro_fc,
    }

# ══════════════════════════════════════════════════════════════
# STEP 0 — WELCOME
# ══════════════════════════════════════════════════════════════
if st.session_state["step"] == 0:
    st.markdown(wizard_bar(0), unsafe_allow_html=True)
    st.markdown(f"""
<div class="welcome-card">
  <h3 style="margin-top:0;color:#1d4ed8">{t('welcome_title')}</h3>
  <p style="color:#334155;margin-bottom:14px">{t('welcome_body')}</p>
  <b style="color:#1e3a8a">{t('welcome_prepare')}</b>
  <ul style="color:#334155;margin-top:8px;margin-bottom:14px">
    {''.join(f"<li>{item}</li>" for item in t('welcome_items'))}
  </ul>
  <div style="background:#fefce8;border:1px solid #fde047;border-radius:10px;padding:10px 14px;color:#713f12;font-size:.87rem">
    ⚠️ {t('welcome_disclaimer')}
  </div>
</div>""", unsafe_allow_html=True)

    if st.button(t("btn_start"), type="primary", use_container_width=True):
        st.session_state["step"] = 1
        st.rerun()
    st.stop()

# ══════════════════════════════════════════════════════════════
# STEP 1 — LOAN DETAILS
# ══════════════════════════════════════════════════════════════
if st.session_state["step"] == 1:
    st.markdown(wizard_bar(1), unsafe_allow_html=True)
    st.markdown(f"### {t('s1_title')}")

    c1, c2, c3 = st.columns(3)
    with c1:
        loan_amount = st.number_input(t("loan_amount"), min_value=1_000_000.0,
                                      value=st.session_state.get("loan_amount", 50_000_000.0),
                                      step=500_000.0, format="%.0f")
        st.markdown(f'<div class="fmt">{fmt_hint(loan_amount)}</div>', unsafe_allow_html=True)
    with c2:
        annual_interest_pct = st.number_input(t("annual_interest"),
                                               min_value=0.1, max_value=100.0,
                                               value=st.session_state.get("annual_interest_pct", 28.0),
                                               step=0.5)
    with c3:
        yr_lbl = t("yr")
        loan_term_years = st.selectbox(
            t("loan_term"),
            [1,2,3,5,7,10,15,20],
            index=[1,2,3,5,7,10,15,20].index(st.session_state.get("loan_term_years", 5)),
            format_func=lambda x: f"{x} {yr_lbl}",
        )
    loan_term_months = int(loan_term_years * 12)

    c4, c5 = st.columns([2,1])
    with c4:
        loan_start = st.date_input(t("loan_start"),
                                   value=st.session_state.get("loan_start", date(2026,1,1)))
    with c5:
        st.metric(t("loan_term"), f"{loan_term_months} {t('term_months_lbl')}")

    est_pmt   = annuity(loan_amount, annual_interest_pct, loan_term_months)
    est_total = est_pmt * loan_term_months
    p1, p2 = st.columns(2)
    with p1: simple_metric(t("est_payment"), fmt_uzs(est_pmt))
    with p2: simple_metric(t("est_total"),   fmt_uzs(est_total))

    _, nb = st.columns([1,1])
    with nb:
        if st.button(t("btn_next"), type="primary", use_container_width=True):
            st.session_state.update({
                "loan_amount": loan_amount, "annual_interest_pct": annual_interest_pct,
                "loan_term_years": loan_term_years, "loan_term_months": loan_term_months,
                "loan_start": loan_start,
            })
            st.session_state["step"] = 2
            st.rerun()
    st.stop()

# ══════════════════════════════════════════════════════════════
# STEP 2 — MONTHLY BUDGET
# ══════════════════════════════════════════════════════════════
if st.session_state["step"] == 2:
    st.markdown(wizard_bar(2), unsafe_allow_html=True)
    st.markdown(f"### {t('s2_title')}")

    est_pmt = annuity(
        st.session_state.get("loan_amount",50_000_000),
        st.session_state.get("annual_interest_pct",28.0),
        st.session_state.get("loan_term_months",60),
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        monthly_income = st.number_input(t("monthly_income"), min_value=1.0,
                                         value=st.session_state.get("monthly_income",5_000_000.0),
                                         step=100_000.0, format="%.0f")
        st.markdown(f'<div class="fmt">{fmt_hint(monthly_income)}</div>', unsafe_allow_html=True)
    with c2:
        essential_exp = st.number_input(t("essential_exp"), min_value=0.0,
                                        value=st.session_state.get("essential_exp",2_000_000.0),
                                        step=100_000.0, format="%.0f",
                                        help=t("essential_exp_help"))
        st.markdown(f'<div class="fmt">{fmt_hint(essential_exp)}</div>', unsafe_allow_html=True)
    with c3:
        flexible_exp = st.number_input(t("flexible_exp"), min_value=0.0,
                                       value=st.session_state.get("flexible_exp",500_000.0),
                                       step=50_000.0, format="%.0f",
                                       help=t("flexible_exp_help"))
        st.markdown(f'<div class="fmt">{fmt_hint(flexible_exp)}</div>', unsafe_allow_html=True)

    c4, c5, c6 = st.columns(3)
    with c4:
        existing_pmts = st.number_input(t("existing_pmts"), min_value=0.0,
                                        value=st.session_state.get("existing_pmts",0.0),
                                        step=50_000.0, format="%.0f",
                                        help=t("existing_pmts_help"))
        st.markdown(f'<div class="fmt">{fmt_hint(existing_pmts)}</div>', unsafe_allow_html=True)
    with c5:
        existing_months = st.number_input(t("existing_months"), min_value=0, max_value=360,
                                          value=st.session_state.get("existing_months",0),
                                          step=1, help=t("existing_months_help"))
    with c6:
        savings = st.number_input(t("savings"), min_value=0.0,
                                  value=st.session_state.get("savings",500_000.0),
                                  step=100_000.0, format="%.0f")
        st.markdown(f'<div class="fmt">{fmt_hint(savings)}</div>', unsafe_allow_html=True)

    c7, c8 = st.columns(2)
    with c7:
        salary_day  = st.selectbox(t("salary_day"),  list(range(1,32)),
                                   index=st.session_state.get("salary_day",14),
                                   format_func=lambda x: str(x))
    with c8:
        payment_day = st.selectbox(t("payment_day"), list(range(1,32)),
                                   index=st.session_state.get("payment_day",9),
                                   format_func=lambda x: str(x))

    # Live budget preview
    free = monthly_income - essential_exp - flexible_exp - existing_pmts - est_pmt
    free_cls = "bp-neg" if free < 0 else ""
    free_str = fmt_uzs(abs(free)) if free >= 0 else f"−{fmt_uzs(abs(free))}"
    st.markdown(f"""
<div class="soft-card" style="margin-top:10px;margin-bottom:8px">
  <div style="font-weight:800;font-size:.88rem;color:#1e3a8a;margin-bottom:8px">📊 {t('budget_preview')}</div>
  <div class="bp-row"><span class="bp-lbl">{t('bp_income')}</span><span class="bp-val">{fmt_uzs(monthly_income)}</span></div>
  <div class="bp-row"><span class="bp-lbl">{t('bp_essential')}</span><span class="bp-val">−{fmt_uzs(essential_exp)}</span></div>
  <div class="bp-row"><span class="bp-lbl">{t('bp_flexible')}</span><span class="bp-val">−{fmt_uzs(flexible_exp)}</span></div>
  <div class="bp-row"><span class="bp-lbl">{t('bp_existing')}</span><span class="bp-val">−{fmt_uzs(existing_pmts)}</span></div>
  <div class="bp-row"><span class="bp-lbl bp-blue">{t('bp_new')}</span><span class="bp-val bp-blue">−{fmt_uzs(est_pmt)}</span></div>
  <div class="bp-row"><span class="bp-lbl">{t('bp_left')}</span><span class="bp-val {free_cls}">{free_str}</span></div>
</div>""", unsafe_allow_html=True)

    if free < 0:
        st.markdown(f'<div class="warn-box">{t("warning_negative")}</div>', unsafe_allow_html=True)
    elif free < monthly_income * 0.10:
        st.markdown(f'<div class="warn-box">{t("warning_tight")}</div>', unsafe_allow_html=True)

    bk, nxt = st.columns(2)
    with bk:
        if st.button(t("btn_back"), use_container_width=True):
            st.session_state["step"] = 1; st.rerun()
    with nxt:
        if st.button(t("btn_next"), type="primary", use_container_width=True):
            if monthly_income <= 0:
                st.error(t("err_income"))
            else:
                st.session_state.update({
                    "monthly_income": monthly_income, "essential_exp": essential_exp,
                    "flexible_exp": flexible_exp, "existing_pmts": existing_pmts,
                    "existing_months": existing_months, "savings": savings,
                    "salary_day": salary_day-1, "payment_day": payment_day-1,
                    "salary_day_val": salary_day, "payment_day_val": payment_day,
                })
                st.session_state["step"] = 3; st.rerun()
    st.stop()

# ══════════════════════════════════════════════════════════════
# STEP 3 — PERSONAL SITUATION
# ══════════════════════════════════════════════════════════════
if st.session_state["step"] == 3:
    st.markdown(wizard_bar(3), unsafe_allow_html=True)
    st.markdown(f"### {t('s3_title')}")

    qa, qb = st.columns(2)
    with qa:
        sal_ans = st.radio(t("q_salary_stable"),
                           [t("q_sal_yes"), t("q_sal_no")], horizontal=True,
                           index=0 if st.session_state.get("salary_stable",True) else 1)
        salary_stable = sal_ans == t("q_sal_yes")

        pen_ans = st.radio(t("q_penalties"),
                           [t("q_pen_yes"), t("q_pen_no")], horizontal=True,
                           index=0 if st.session_state.get("knows_penalties",True) else 1)
        knows_penalties = pen_ans == t("q_pen_yes")

        refi_ans = st.radio(t("q_refi"),
                            [t("q_refi_no"), t("q_refi_yes")], horizontal=True,
                            index=1 if st.session_state.get("is_refi",False) else 0)
        is_refi = refi_ans == t("q_refi_yes")

    with qb:
        purpose_opts = t("q_purpose_opts")
        prev_purpose = st.session_state.get("loan_purpose", purpose_opts[0])
        if prev_purpose not in purpose_opts: prev_purpose = purpose_opts[0]
        loan_purpose = st.selectbox(t("q_purpose"), purpose_opts,
                                    index=purpose_opts.index(prev_purpose))

        delay_ans = st.radio(t("q_delay"),
                             [t("q_del_yes"), t("q_del_no")], horizontal=True,
                             index=0 if st.session_state.get("can_pay_if_delayed",True) else 1)
        can_pay_if_delayed = delay_ans == t("q_del_yes")

        savings_cover = st.selectbox(t("q_savings_months"), [0,1,2,3,6,12],
                                     index=st.session_state.get("savings_cover_idx",1),
                                     format_func=lambda x: str(x))

    st.markdown(f"---\n**{t('s3_assumptions')}**")
    proj_labels = [t("proj_avg"), t("proj_fixed"), t("proj_none")]
    proj_keys   = ["avg","fixed","none"]
    pm, pg, pi  = st.columns(3)
    with pm:
        proj_lbl = st.selectbox(t("proj_salary"), proj_labels,
                                index=proj_keys.index(st.session_state.get("proj_mode","avg")))
        proj_mode = proj_keys[proj_labels.index(proj_lbl)]
    with pg:
        proj_growth_pct = st.number_input(t("proj_pct"), min_value=-20.0, max_value=100.0,
                                          value=st.session_state.get("proj_growth_pct",8.0),
                                          step=0.5, disabled=(proj_mode!="fixed"))
    with pi:
        exp_grow_infl = st.toggle(t("proj_infl"), value=st.session_state.get("exp_grow_infl",True))

    st.markdown(f'<div class="info-box">ℹ️ {t("context_note")}</div>', unsafe_allow_html=True)

    bk, calc = st.columns(2)
    with bk:
        if st.button(t("btn_back"), use_container_width=True):
            st.session_state["step"] = 2; st.rerun()
    with calc:
        if st.button(t("btn_calc"), type="primary", use_container_width=True):
            st.session_state.update({
                "salary_stable": salary_stable, "knows_penalties": knows_penalties,
                "is_refi": is_refi, "loan_purpose": loan_purpose,
                "can_pay_if_delayed": can_pay_if_delayed,
                "savings_cover_idx": [0,1,2,3,6,12].index(savings_cover),
                "savings_cover": savings_cover,
                "proj_mode": proj_mode, "proj_growth_pct": proj_growth_pct,
                "exp_grow_infl": exp_grow_infl,
            })
            # Build user object and run simulation
            user = UserInput(
                loan_amount         = st.session_state["loan_amount"],
                annual_interest_pct = st.session_state["annual_interest_pct"],
                loan_term_months    = st.session_state["loan_term_months"],
                monthly_income      = st.session_state["monthly_income"],
                essential_exp       = st.session_state["essential_exp"],
                flexible_exp        = st.session_state["flexible_exp"],
                existing_pmts       = st.session_state["existing_pmts"],
                existing_months     = int(st.session_state["existing_months"]),
                savings             = st.session_state["savings"],
                salary_day          = int(st.session_state["salary_day_val"]),
                payment_day         = int(st.session_state["payment_day_val"]),
                loan_start_str      = str(st.session_state["loan_start"]),
                proj_mode           = proj_mode,
                proj_growth_pct     = proj_growth_pct,
                exp_grow_infl       = exp_grow_infl,
                salary_stable       = salary_stable,
                loan_purpose        = loan_purpose,
                knows_penalties     = knows_penalties,
                can_pay_if_delayed  = can_pay_if_delayed,
                is_refi             = is_refi,
                savings_cover_months= int(savings_cover),
            )
            lm = st.session_state["loan_term_months"]
            macro_fc = build_macro_forecast(str(st.session_state["loan_start"]), lm)
            if len(macro_fc) < lm:
                st.error(t("err_forecast")); st.stop()
            result = simulate(user, macro_fc)
            st.session_state["sim_result"] = result
            st.session_state["user_obj"]   = user
            st.session_state["sim_done"]   = True
            st.session_state["step"]       = 4
            st.rerun()
    st.stop()

# ══════════════════════════════════════════════════════════════
# STEP 4 — RESULT
# ══════════════════════════════════════════════════════════════
if st.session_state["step"] == 4 and st.session_state.get("sim_done"):
    st.markdown(wizard_bar(4), unsafe_allow_html=True)

    R    = st.session_state["sim_result"]
    user: UserInput = st.session_state["user_obj"]
    sim  = R["sim"]
    level = R["result"]

    # ── Main result card
    st.markdown(f"## {t('s4_title')}")
    st.markdown(f"<p style='color:#64748b;font-size:.9rem'>{t('result_sub')}</p>", unsafe_allow_html=True)

    box_map = {
        "Low":      ("rbox-low",  "r_low_title",  "r_low_body"),
        "Medium":   ("rbox-med",  "r_med_title",  "r_med_body"),
        "High":     ("rbox-high", "r_high_title", "r_high_body"),
        "Critical": ("rbox-crit", "r_crit_title", "r_crit_body"),
    }
    bx, tk, bk = box_map.get(level, box_map["Medium"])
    st.markdown(f"""
<div class="{bx}">
  <h3 style="margin-top:0">{t(tk)}</h3>
  <p style="margin-bottom:0">{t(bk)}</p>
</div>""", unsafe_allow_html=True)

    # ── 5 key metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1: simple_metric(t("lbl_monthly_pmt"),   fmt_uzs(R["monthly_payment"]))
    with m2: simple_metric(t("lbl_pct_income"),    fmt_pct(R["avg_pti_pct"]))
    with m3: simple_metric(t("lbl_total_pressure"),fmt_pct(R["max_pressure_pct"]))
    with m4: simple_metric(t("lbl_money_left"),    fmt_uzs(R["min_cash"]))
    with m5: simple_metric(t("lbl_first_risky"),
                            str(R["first_risky"]) if R["first_risky"] is not None else t("n_a"))

    # ── Burden distribution pills
    st.markdown(f"#### {t('dist_title')}")
    d1, d2, d3, d4 = st.columns(4)
    for lvl, col, lbl_k in [("Low",d1,"lbl_low_m"),("Medium",d2,"lbl_med_m"),
                              ("High",d3,"lbl_high_m"),("Critical",d4,"lbl_crit_m")]:
        with col:
            st.markdown(pressure_pill(lvl), unsafe_allow_html=True)
            cnt = R[{"Low":"low_months","Medium":"medium_months",
                     "High":"high_months","Critical":"critical_months"}[lvl]]
            st.metric(t(lbl_k), cnt)

    # ── Structured recommendations
    st.markdown("---")

    # WHAT THIS MEANS
    st.markdown(f'<div class="rec-sec">📌 {t("rec_sec_means")}</div>', unsafe_allow_html=True)
    means_key = {"Low":"means_low","Medium":"means_med","High":"means_high","Critical":"means_crit"}[level]
    st.write(t(means_key))

    # WHAT TO CHECK
    checks: list[str] = []
    if user.payment_day < user.salary_day:      checks.append(t("chk_payment_date"))
    if not user.knows_penalties:                 checks.append(t("chk_penalties"))
    checks.append(t("chk_total"))
    if R["min_cash"] < user.monthly_income * 0.5: checks.append(t("chk_buffer"))
    if checks:
        st.markdown(f'<div class="rec-sec">✅ {t("rec_sec_check")}</div>', unsafe_allow_html=True)
        for c in checks: st.write(f"- {c}")

    # HOW TO REDUCE
    reduce_items: list[str] = []
    if R["avg_pti_pct"] >= 25:          reduce_items.append(t("red_amount"))
    if R["avg_pti_pct"] >= 20:          reduce_items.append(t("red_term"))
    if user.flexible_exp > 0:           reduce_items.append(t("red_flex"))
    if R["max_pressure_pct"] >= 35:     reduce_items.append(t("red_extra_loans"))
    if reduce_items:
        st.markdown(f'<div class="rec-sec">📉 {t("rec_sec_reduce")}</div>', unsafe_allow_html=True)
        for r in reduce_items: st.write(f"- {r}")

    # WHEN TO BE CAREFUL
    careful: list[str] = []
    if not user.salary_stable:          careful.append(t("car_salary"))
    if user.payment_day < user.salary_day: careful.append(t("car_timing"))
    non_urg_kw = ["Consumer goods","Travel","Potreb","Putesh","Sayohat","Iste'mol"]
    if any(kw.lower() in user.loan_purpose.lower() for kw in non_urg_kw):
        careful.append(t("car_non_urgent"))
    if user.is_refi:                    careful.append(t("car_refi"))
    avg_sal_val = float(sim["expected_avg_salary"].mean())
    final_inc   = float(sim["projected_income"].iloc[-1])
    if avg_sal_val>0 and final_inc/avg_sal_val<0.80: careful.append(t("car_low_income"))
    if not user.can_pay_if_delayed:     careful.append(t("car_no_buffer"))
    high_macro = (sim["macro_pressure"]=="High").sum() / len(sim) if len(sim) else 0
    if high_macro > 0.30:               careful.append(t("car_macro"))
    if careful:
        st.markdown(f'<div class="rec-sec">⚠️ {t("rec_sec_careful")}</div>', unsafe_allow_html=True)
        for c in careful: st.write(f"- {c}")

    # ── Expanders (charts, table, macro, methodology)
    COLORS = {"Low":"#10b981","Medium":"#f59e0b","High":"#f97316","Critical":"#ef4444"}

    with st.expander(f"📈 {t('exp_charts')}"):
        # Chart 1: PTI over time
        st.markdown(f"**{t('chart_pti')}**")
        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(x=sim["date"], y=sim["payment_to_income_pct"],
            mode="lines", name=t("lbl_pct_income"),
            line=dict(color="#2563eb",width=2.5),
            hovertemplate="%{x|%b %Y}: %{y:.1f}%<extra></extra>"))
        fig1.add_trace(go.Scatter(x=sim["date"], y=sim["total_loan_pressure_pct"],
            mode="lines", name=t("lbl_total_pressure"),
            line=dict(color="#7c3aed",width=2,dash="dash"),
            hovertemplate="%{x|%b %Y}: %{y:.1f}%<extra></extra>"))
        for thr, clr, lbl in [(30,"#10b981","30%"),(40,"#f59e0b","40%"),(50,"#ef4444","50%")]:
            fig1.add_hline(y=thr, line_dash="dot", line_color=clr,
                           annotation_text=lbl, annotation_position="right")
        fig1.update_layout(height=300, margin=dict(t=10,b=30,l=40,r=70),
            paper_bgcolor="white", plot_bgcolor="#f8fafc",
            legend=dict(orientation="h",y=-0.25), xaxis_title="", yaxis_title="%",
            hovermode="x unified")
        st.plotly_chart(fig1, use_container_width=True)

        # Chart 2: Free cash
        st.markdown(f"**{t('chart_cash')}**")
        bar_colors = [COLORS.get(b,"#2563eb") for b in sim["loan_pressure_level"]]
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=sim["date"], y=sim["monthly_cash_after_pmts"],
            marker_color=bar_colors,
            hovertemplate="%{x|%b %Y}: %{y:,.0f} UZS<extra></extra>", name=""))
        fig2.add_hline(y=0, line_color="#ef4444", line_width=1.5)
        fig2.update_layout(height=270, margin=dict(t=10,b=30,l=40,r=20),
            paper_bgcolor="white", plot_bgcolor="#f8fafc",
            xaxis_title="", yaxis_title="UZS", showlegend=False, hovermode="x unified")
        st.plotly_chart(fig2, use_container_width=True)

    with st.expander(f"📊 {t('exp_macro')}"):
        mf = R["macro_fc"]
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=mf["date"], y=mf["inflation_yoy_pct"],
            mode="lines", name="Inflation %", line=dict(color="#f97316",width=2)))
        fig3.add_trace(go.Scatter(x=mf["date"], y=mf["policy_rate_pct"],
            mode="lines", name="Rate %", line=dict(color="#7c3aed",width=2)))
        fig3.add_trace(go.Scatter(x=mf["date"], y=mf["real_wage_growth_pct"],
            mode="lines", name="Real wage growth %",
            line=dict(color="#10b981",width=2,dash="dash")))
        fig3.update_layout(height=260, margin=dict(t=10,b=30,l=40,r=20),
            paper_bgcolor="white", plot_bgcolor="#f8fafc",
            legend=dict(orientation="h",y=-0.28),
            xaxis_title="", yaxis_title="%", hovermode="x unified")
        st.plotly_chart(fig3, use_container_width=True)
        st.markdown(f"<p style='color:#64748b;font-size:.8rem'>{t('macro_note')}</p>",
                    unsafe_allow_html=True)

    with st.expander(f"🗂️ {t('exp_table')}"):
        show_cols = ["date","loan_month","monthly_payment","projected_income",
                     "projected_essential_exp","projected_flexible_exp",
                     "payment_to_income_pct","total_loan_pressure_pct",
                     "monthly_cash_after_pmts","projected_balance","loan_pressure_level"]
        tbl = sim[show_cols].copy()
        tbl["loan_pressure_level"] = tbl["loan_pressure_level"].map(
            lambda x: {"Low":t("low"),"Medium":t("medium"),
                       "High":t("high"),"Critical":t("critical")}.get(x,x))
        tbl.columns = ["Date","Month","Payment","Income","Ess. exp","Flex. exp",
                       "PTI %","Total pressure %","Free cash","Balance","Pressure"]
        fmt_d = {c:"{:,.0f}" for c in ["Payment","Income","Ess. exp","Flex. exp",
                                        "Free cash","Balance"]}
        fmt_d.update({"PTI %":"{:.1f}","Total pressure %":"{:.1f}"})
        st.dataframe(tbl.style.format(fmt_d), use_container_width=True, hide_index=True)
        csv = sim.to_csv(index=False).encode("utf-8")
        st.download_button(t("download_csv"), data=csv,
                           file_name="loan_simulation.csv", mime="text/csv")

    with st.expander(f"🔬 {t('exp_method')}"):
        st.markdown(t("method_body"))

    # ── Restart button
    st.markdown("---")
    if st.button("← " + t("step0") + " / " + t("btn_start"), use_container_width=False):
        for k in ["step","sim_done","sim_result","user_obj"]:
            if k in st.session_state: del st.session_state[k]
        st.session_state["step"] = 0
        st.rerun()

    st.markdown(f"<div class='disclaimer'>{t('disclaimer')}</div>", unsafe_allow_html=True)

