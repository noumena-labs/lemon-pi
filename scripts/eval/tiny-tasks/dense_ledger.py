"""Compact double-entry ledger, multi-currency valuation, aging, and closing engine."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ACCOUNT_TYPES = ("asset", "liability", "equity", "revenue", "expense")
DEBIT_NORMAL = frozenset({"asset", "expense"})
# Note: normal balance polarity is checked by account_balance() and trial_balance().
CREDIT_NORMAL = frozenset({"liability", "equity"})

CURRENCY_PRECISION: Dict[str, int] = {"USD": 2, "EUR": 2, "GBP": 2, "CAD": 2, "JPY": 0, "CHF": 2}
DEFAULT_AGING_BUCKETS: Tuple[Tuple[str, int, Optional[int]], ...] = (("current", 0, 30), ("31-60", 31, 60), ("61-90", 61, 90), ("90+", 91, None))


class LedgerError(ValueError):
    """Raised when an account, posting, currency rate, or closing operation violates accounting rules."""


@dataclass(frozen=True)
class Account:
    code: str; name: str; kind: str; currency: str = "USD"; active: bool = True; tags: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.code or not self.code.strip(): raise LedgerError("Account code must not be blank")
        if self.kind not in ACCOUNT_TYPES: raise LedgerError(f"Unsupported account type: {self.kind!r}")
        if self.currency not in CURRENCY_PRECISION: raise LedgerError(f"Unsupported currency: {self.currency!r}")


@dataclass(frozen=True)
class PostingLine:
    account: str; debit: float = 0.0; credit: float = 0.0; currency: str = "USD"; memo: str = ""; party: str = ""

    def __post_init__(self) -> None:
        if self.debit < 0 or self.credit < 0: raise LedgerError("Debit and credit amounts must be non-negative")
        if self.debit > 0 and self.credit > 0: raise LedgerError("A single posting line cannot carry both debit and credit")
        if self.debit == 0 and self.credit == 0: raise LedgerError("A posting line must have a non-zero debit or credit")
        if self.currency not in CURRENCY_PRECISION: raise LedgerError(f"Unsupported currency: {self.currency!r}")


@dataclass(frozen=True)
class JournalEntry:
    entry_id: str; booked_on: date; description: str; lines: Tuple[PostingLine, ...]; reference: str = ""; is_closing: bool = False; due_on: Optional[date] = None

    def total_debits(self) -> float: return round(sum(line.debit for line in self.lines), 6)
    def total_credits(self) -> float: return round(sum(line.credit for line in self.lines), 6)
    def currencies(self) -> Tuple[str, ...]: return tuple(sorted({line.currency for line in self.lines}))


@dataclass
class ExchangeTable:
    base: str = "USD"; rates_to_base: Dict[str, float] = field(default_factory=lambda: {"USD": 1.0, "EUR": 1.10, "GBP": 1.25, "CAD": 0.74, "JPY": 0.0067, "CHF": 1.12})

    def set_rate(self, currency: str, to_base: float) -> None:
        if currency not in CURRENCY_PRECISION: raise LedgerError(f"Unknown currency: {currency}")
        if to_base <= 0: raise LedgerError(f"Exchange rate must be positive: {to_base}")
        self.rates_to_base[currency] = float(to_base)

    def rate(self, currency: str) -> float:
        if currency == self.base: return 1.0
        if currency not in self.rates_to_base: raise LedgerError(f"Missing exchange rate for {currency} -> {self.base}")
        return self.rates_to_base[currency]

    def to_base(self, amount: float, currency: str) -> float:
        """Convert an amount denominated in `currency` into `self.base` (e.g. 100 EUR * 1.10 = 110 USD)."""
        if currency == self.base: return round(amount, CURRENCY_PRECISION[self.base])
        return round(amount / self.rate(currency), CURRENCY_PRECISION[self.base])

    def from_base(self, amount: float, currency: str) -> float:
        if currency == self.base: return round(amount, CURRENCY_PRECISION[self.base])
        return round(amount / self.rate(currency), CURRENCY_PRECISION[currency])


def round_money(amount: float, currency: str = "USD") -> float:
    return round(float(amount), CURRENCY_PRECISION.get(currency, 2))


def normalize_code(code: str) -> str:
    cleaned = code.strip().upper().replace(" ", "-")
    if not cleaned: raise LedgerError("Account code cannot be empty")
    return cleaned


def is_debit_normal(kind: str) -> bool:
    if kind not in ACCOUNT_TYPES: raise LedgerError(f"Unknown account kind: {kind}")
    return kind in DEBIT_NORMAL


def signed_delta(kind: str, debit: float, credit: float) -> float:
    """Return signed contribution to an account's normal balance."""
    if kind in CREDIT_NORMAL: return round(credit - debit, 6)
    return round(debit - credit, 6)


def parse_iso_date(value: str) -> date:
    parts = value.strip().split("-")
    if len(parts) != 3: raise LedgerError(f"Invalid ISO date: {value!r}")
    return date(int(parts[0]), int(parts[1]), int(parts[2]))


class Ledger:
    def __init__(self, base_currency: str = "USD", fx: Optional[ExchangeTable] = None) -> None:
        if base_currency not in CURRENCY_PRECISION: raise LedgerError(f"Unsupported base currency: {base_currency}")
        self.base_currency = base_currency; self.fx = fx if fx is not None else ExchangeTable(base=base_currency)
        self.accounts: Dict[str, Account] = {}; self.entries: List[JournalEntry] = []; self._seq = 0; self.closed_through: Optional[date] = None

    def add_account(self, code: str, name: str, kind: str, currency: Optional[str] = None, tags: Iterable[str] = ()) -> Account:
        norm = normalize_code(code)
        if norm in self.accounts: raise LedgerError(f"Duplicate account code: {norm}")
        acct = Account(code=norm, name=name.strip(), kind=kind, currency=currency or self.base_currency, tags=tuple(tags))
        self.accounts[norm] = acct
        return acct

    def deactivate_account(self, code: str) -> None:
        norm = normalize_code(code)
        if norm not in self.accounts: raise LedgerError(f"Unknown account: {norm}")
        if abs(self.account_balance(norm)) > 0.005: raise LedgerError(f"Cannot deactivate non-zero account {norm}")
        acct = self.accounts[norm]
        self.accounts[norm] = Account(code=acct.code, name=acct.name, kind=acct.kind, currency=acct.currency, active=False, tags=acct.tags)

    def get_account(self, code: str) -> Account:
        norm = normalize_code(code)
        if norm not in self.accounts: raise LedgerError(f"Unknown account: {norm}")
        return self.accounts[norm]

    def accounts_by_kind(self, kind: str) -> List[Account]:
        return [acct for acct in sorted(self.accounts.values(), key=lambda a: a.code) if acct.kind == kind]

    def post(self, booked_on: date, description: str, lines: Sequence[PostingLine], reference: str = "", is_closing: bool = False, due_on: Optional[date] = None) -> JournalEntry:
        if not lines or len(lines) < 2: raise LedgerError("Journal entry requires at least two posting lines")
        if self.closed_through is not None and booked_on <= self.closed_through and not is_closing: raise LedgerError(f"Period through {self.closed_through} is closed")
        normalized: List[PostingLine] = []; base_dr = 0.0; base_cr = 0.0
        for line in lines:
            acct = self.get_account(line.account)
            if not acct.active: raise LedgerError(f"Account {acct.code} is inactive")
            fixed = PostingLine(account=acct.code, debit=round_money(line.debit, line.currency), credit=round_money(line.credit, line.currency), currency=line.currency, memo=line.memo, party=line.party)
            base_dr += self.fx.to_base(fixed.debit, fixed.currency); base_cr += self.fx.to_base(fixed.credit, fixed.currency)
            normalized.append(fixed)
        if abs(round(base_dr - base_cr, 2)) > 0.01: raise LedgerError(f"Entry out of balance in {self.base_currency}: debits={base_dr:.2f}, credits={base_cr:.2f}")
        self._seq += 1
        entry = JournalEntry(entry_id=f"JE-{self._seq:05d}", booked_on=booked_on, description=description.strip(), lines=tuple(normalized), reference=reference, is_closing=is_closing, due_on=due_on)
        self.entries.append(entry)
        return entry

    def entries_in_range(self, start: Optional[date] = None, end: Optional[date] = None, include_closing: bool = True) -> List[JournalEntry]:
        out: List[JournalEntry] = []
        for entry in self.entries:
            if not include_closing and entry.is_closing: continue
            if start is not None and entry.booked_on < start: continue
            if end is not None and entry.booked_on > end: continue
            out.append(entry)
        return out

    def account_balance(self, code: str, as_of: Optional[date] = None, include_closing: bool = True) -> float:
        acct = self.get_account(code); total = 0.0
        for entry in self.entries_in_range(end=as_of, include_closing=include_closing):
            for line in entry.lines:
                if line.account != acct.code: continue
                dr = self.fx.to_base(line.debit, line.currency); cr = self.fx.to_base(line.credit, line.currency)
                total += signed_delta(acct.kind, dr, cr)
        return round_money(total, self.base_currency)

    def account_activity(self, code: str, start: date, end: date, include_closing: bool = False) -> Tuple[float, float, float]:
        acct = self.get_account(code); dr_sum = 0.0; cr_sum = 0.0
        for entry in self.entries_in_range(start=start, end=end, include_closing=include_closing):
            for line in entry.lines:
                if line.account != acct.code: continue
                dr_sum += self.fx.to_base(line.debit, line.currency); cr_sum += self.fx.to_base(line.credit, line.currency)
        return round_money(dr_sum, self.base_currency), round_money(cr_sum, self.base_currency), round_money(signed_delta(acct.kind, dr_sum, cr_sum), self.base_currency)

    def trial_balance(self, as_of: Optional[date] = None, include_closing: bool = True) -> Dict[str, Tuple[float, float]]:
        rows: Dict[str, Tuple[float, float]] = {}
        for code in sorted(self.accounts):
            acct = self.accounts[code]; bal = self.account_balance(code, as_of=as_of, include_closing=include_closing)
            if abs(bal) < 0.005: continue
            if is_debit_normal(acct.kind): rows[code] = (bal, 0.0) if bal >= 0 else (0.0, round_money(-bal, self.base_currency))
            else: rows[code] = (0.0, bal) if bal >= 0 else (round_money(-bal, self.base_currency), 0.0)
        return rows

    def trial_balance_totals(self, as_of: Optional[date] = None, include_closing: bool = True) -> Tuple[float, float]:
        tb = self.trial_balance(as_of=as_of, include_closing=include_closing)
        return round_money(sum(dr for dr, _ in tb.values()), self.base_currency), round_money(sum(cr for _, cr in tb.values()), self.base_currency)

    def income_statement(self, start: date, end: date) -> Dict[str, float]:
        revenues = sum(self.account_activity(a.code, start, end, include_closing=False)[2] for a in self.accounts_by_kind("revenue"))
        expenses = sum(self.account_activity(a.code, start, end, include_closing=False)[2] for a in self.accounts_by_kind("expense"))
        return {"revenue": round_money(revenues, self.base_currency), "expense": round_money(expenses, self.base_currency), "net_income": round_money(revenues - expenses, self.base_currency)}

    def balance_sheet(self, as_of: Optional[date] = None) -> Dict[str, float]:
        assets = sum(self.account_balance(a.code, as_of=as_of) for a in self.accounts_by_kind("asset"))
        liabilities = sum(self.account_balance(a.code, as_of=as_of) for a in self.accounts_by_kind("liability"))
        equity = sum(self.account_balance(a.code, as_of=as_of) for a in self.accounts_by_kind("equity"))
        return {"assets": round_money(assets, self.base_currency), "liabilities": round_money(liabilities, self.base_currency), "equity": round_money(equity, self.base_currency)}

    def aging_report(self, receivable_code: str, as_of: date, buckets: Sequence[Tuple[str, int, Optional[int]]] = DEFAULT_AGING_BUCKETS) -> Dict[str, Dict[str, float]]:
        acct = self.get_account(receivable_code); per_party: Dict[str, Dict[str, float]] = {}
        for entry in self.entries_in_range(end=as_of, include_closing=False):
            anchor = entry.due_on or entry.booked_on; age = max(0, (as_of - anchor).days)
            bucket_name = next((name for name, lo, hi in buckets if age >= lo and (hi is None or age <= hi)), buckets[-1][0])
            for line in entry.lines:
                if line.account != acct.code: continue
                party = line.party or "UNASSIGNED"; net = self.fx.to_base(line.debit, line.currency) - self.fx.to_base(line.credit, line.currency)
                slot = per_party.setdefault(party, {name: 0.0 for name, _, _ in buckets})
                slot[bucket_name] = round_money(slot[bucket_name] + net, self.base_currency)
        return {party: vals for party, vals in sorted(per_party.items()) if any(abs(v) >= 0.005 for v in vals.values())}

    def party_statement(self, account_code: str, party: str, as_of: Optional[date] = None) -> List[Tuple[str, date, str, float]]:
        acct = self.get_account(account_code); items: List[Tuple[str, date, str, float]] = []
        for entry in self.entries_in_range(end=as_of, include_closing=False):
            for line in entry.lines:
                if line.account == acct.code and line.party == party:
                    delta = signed_delta(acct.kind, self.fx.to_base(line.debit, line.currency), self.fx.to_base(line.credit, line.currency))
                    items.append((entry.entry_id, entry.booked_on, line.memo or entry.description, round_money(delta, self.base_currency)))
        return items

    def close_period(self, period_end: date, retained_earnings_code: str) -> Optional[JournalEntry]:
        re_acct = self.get_account(retained_earnings_code)
        if re_acct.kind != "equity": raise LedgerError("Retained earnings account must have kind 'equity'")
        close_lines: List[PostingLine] = []; net_income = 0.0
        for acct in self.accounts_by_kind("revenue"):
            bal = self.account_balance(acct.code, as_of=period_end, include_closing=True)
            if abs(bal) < 0.005: continue
            close_lines.append(PostingLine(account=acct.code, debit=bal if bal > 0 else 0.0, credit=-bal if bal < 0 else 0.0, currency=self.base_currency, memo="Close revenue"))
            net_income += bal
        for acct in self.accounts_by_kind("expense"):
            bal = self.account_balance(acct.code, as_of=period_end, include_closing=True)
            if abs(bal) < 0.005: continue
            close_lines.append(PostingLine(account=acct.code, credit=bal if bal > 0 else 0.0, debit=-bal if bal < 0 else 0.0, currency=self.base_currency, memo="Close expense"))
            net_income -= bal
        if not close_lines:
            self.closed_through = period_end
            return None
        net_income = round_money(net_income, self.base_currency)
        if abs(net_income) >= 0.005:
            close_lines.append(PostingLine(account=re_acct.code, debit=net_income if net_income > 0 else 0.0, credit=-net_income if net_income < 0 else 0.0, currency=self.base_currency, memo="Net income to retained earnings"))
        entry = self.post(period_end, f"Period close through {period_end.isoformat()}", close_lines, reference=f"CLOSE-{period_end.isoformat()}", is_closing=True)
        self.closed_through = period_end
        return entry

    def export_journal_csv(self) -> str:
        buf = io.StringIO(); writer = csv.writer(buf)
        writer.writerow(["entry_id", "booked_on", "description", "account", "debit", "credit", "currency", "party", "memo", "is_closing"])
        for entry in self.entries:
            for line in entry.lines:
                writer.writerow([entry.entry_id, entry.booked_on.isoformat(), entry.description, line.account, f"{line.debit:.2f}", f"{line.credit:.2f}", line.currency, line.party, line.memo, "1" if entry.is_closing else "0"])
        return buf.getvalue()

    def summary_text(self, as_of: Optional[date] = None) -> str:
        tb = self.trial_balance(as_of=as_of); dr_tot, cr_tot = self.trial_balance_totals(as_of=as_of)
        lines = [f"TRIAL BALANCE ({self.base_currency}) as of {as_of.isoformat() if as_of else 'ALL'}"]
        for code, (dr, cr) in tb.items(): lines.append(f"  {code:<10} {self.accounts[code].name:<24} DR {dr:>10.2f}  CR {cr:>10.2f}")
        lines.append(f"  {'TOTAL':<10} {'':<24} DR {dr_tot:>10.2f}  CR {cr_tot:>10.2f}")
        return "\n".join(lines)


def build_standard_ledger(base_currency: str = "USD") -> Ledger:
    led = Ledger(base_currency=base_currency)
    for code, name, kind in (("1000", "Cash", "asset"), ("1100", "Accounts Receivable", "asset"), ("2000", "Accounts Payable", "liability"), ("3000", "Common Stock", "equity"), ("3100", "Retained Earnings", "equity"), ("4000", "Product Revenue", "revenue"), ("4100", "Service Revenue", "revenue"), ("5000", "Cost of Goods Sold", "expense"), ("5100", "Operating Expense", "expense")):
        led.add_account(code, name, kind)
    return led


def recurring_rent(ledger: Ledger, start: date, months: int, monthly_amount: float, cash_code: str = "1000", expense_code: str = "5100") -> List[JournalEntry]:
    posted: List[JournalEntry] = []; cursor = start
    for idx in range(months):
        posted.append(ledger.post(cursor, f"Monthly rent #{idx + 1}", [PostingLine(expense_code, debit=monthly_amount, currency=ledger.base_currency), PostingLine(cash_code, credit=monthly_amount, currency=ledger.base_currency)]))
        cursor = cursor + timedelta(days=30)
    return posted
