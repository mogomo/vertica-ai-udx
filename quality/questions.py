"""Test B: the yes/no questions. Frozen before the first result. See results/test_b/PROTOCOL.md.

Each question: id, dataset, kind, positive labels, ignored labels, question text, short label for zero-shot models.
kind: ordinary, rare, dev (used only for design choices), hebrew (same rows in English and Hebrew).
Labels: Banking77, CLINC150 and MASSIVE = intent. ABCD = subflow. CFPB = "P:product" or "I:issue" or "S:sub-issue".
"""
Q = []


def q(id, ds, kind, pos, text, short, ignore=()):
    Q.append(dict(id=id, ds=ds, kind=kind, pos=list(pos), ignore=list(ignore), text=text, short=short))


# ---- ordinary
q("B1_fee", "banking", "ordinary",
  ["card_payment_fee_charged", "cash_withdrawal_charge", "transfer_fee_charged", "exchange_charge", "top_up_by_card_charge",
   "top_up_by_bank_transfer_charge", "extra_charge_on_statement"],
  "Does the customer ask or complain about a fee or an extra charge (for a card payment, a cash withdrawal, a transfer, a "
  "currency exchange or a top-up)?", "question or complaint about a fee or extra charge")
q("B2_failed", "banking", "ordinary",
  ["declined_card_payment", "declined_cash_withdrawal", "declined_transfer", "failed_transfer", "top_up_failed"],
  "Does the customer say that a payment, a cash withdrawal, a transfer or a top-up was declined or failed?",
  "a payment, withdrawal, transfer or top-up was declined or failed",
  ["beneficiary_not_allowed", "card_not_working", "virtual_card_not_working", "contactless_not_working", "top_up_reverted",
   "reverted_card_payment?"])
q("B3_not_arrived", "banking", "ordinary",
  ["pending_card_payment", "pending_top_up", "pending_transfer", "pending_cash_withdrawal", "transfer_not_received_by_recipient",
   "balance_not_updated_after_bank_transfer", "balance_not_updated_after_cheque_or_cash_deposit"],
  "Does the customer say that money is still pending, or that a transfer, top-up or deposit has not arrived yet?",
  "money is pending or has not arrived", ["transfer_timing", "Refund_not_showing_up"])
q("B4_unknown_tx", "banking", "ordinary",
  ["card_payment_not_recognised", "cash_withdrawal_not_recognised", "direct_debit_payment_not_recognised", "compromised_card"],
  "Does the customer report a payment, withdrawal or direct debit that they do not recognise, or that someone else may be using "
  "their card?", "a transaction the customer does not recognise, or possible card fraud",
  ["extra_charge_on_statement", "lost_or_stolen_card", "lost_or_stolen_phone"])
_ret = ["return_color", "return_size", "return_stain", "mistimed_billing_already_returned"]
q("A1_refund", "abcd", "ordinary", ["refund_initiate", "refund_status", "refund_update"],
  "Does the customer contact the shop about a refund (to ask for one, to check its status or to change it)?",
  "customer asks about a refund", _ret)
q("A2_login", "abcd", "ordinary", ["recover_username", "recover_password", "reset_2fa"],
  "Does the customer have trouble getting into their account (forgotten user name or password, or lost two-factor code)?",
  "customer cannot log in to their account")
q("A3_website", "abcd", "ordinary", ["credit_card", "search_results", "shopping_cart", "slow_speed"],
  "Does the customer report a technical problem with the website (slow pages, search, shopping cart, or a credit card that is not "
  "accepted at checkout)?", "technical problem with the website")
q("A4_shipping", "abcd", "ordinary", ["cost", "manage", "missing", "status"],
  "Does the customer contact the shop about the shipping of an order (missing package, shipping status, shipping cost, or a change "
  "of the shipment)?", "problem or question about the shipping of an order",
  ["status_shipping_question", "status_delivery_time", "status_delivery_date"])
q("F1_debt", "cfpb", "ordinary", ["P:Debt collection"],
  "Is this complaint about a debt collector or about attempts to collect a debt?", "complaint about debt collection")
q("F2_mortgage", "cfpb", "ordinary", ["P:Mortgage"], "Is this complaint about a mortgage?", "complaint about a mortgage")
q("F3_bank_account", "cfpb", "ordinary", ["P:Checking or savings account", "P:Bank account or service"],
  "Is this complaint about a checking account, a savings account or another bank account?",
  "complaint about a checking or savings account")
q("F4_credit_card", "cfpb", "ordinary", ["P:Credit card or prepaid card", "P:Credit card"],
  "Is this complaint about a credit card (the card itself, its charges, its payments or an application for it)?",
  "complaint about a credit card", ["P:Prepaid card"])

# ---- rare (below 2% positive) or subtle
q("R1_charged_twice", "banking", "rare", ["transaction_charged_twice"],
  "Does the customer say that they were charged twice, or more than once, for the same transaction?",
  "charged twice for the same transaction")
q("R2_close_account", "banking", "rare", ["terminate_account"],
  "Does the customer want to close or delete their account?", "customer wants to close their account")
q("R3_competitor", "abcd", "rare", ["bad_price_competitor"],
  "Does the customer complain that a competitor sells the same product at a lower price?",
  "customer says a competitor has a lower price", ["bad_price_yesterday"])
q("R4_mystery_fee", "abcd", "rare", ["status_mystery_fee"],
  "Does the customer ask about an unexpected or unexplained fee that was added to an order?",
  "unexpected fee added to an order")
q("R5_harassment", "cfpb", "rare", ["I:Communication tactics"],
  "Does the consumer complain mainly about how a debt collector contacts them, such as too many calls, calls after being told to "
  "stop, or abusive language?", "debt collector calls too often or uses abusive language")
q("R6_bank_closed", "cfpb", "rare", ["S:Company closed your account"],
  "Does the consumer complain that the company closed their account?", "the company closed the customer's account")
q("R7_report_fraud", "clinc", "rare", ["report_fraud"],
  "Does the user want to report fraud or a fraudulent transaction?", "user reports fraud")

# ---- development questions: used only to fix design choices, never reported as a result
q("D1_credit", "clinc", "dev", ["credit_score", "improve_credit_score", "credit_limit", "credit_limit_change"],
  "Does the user ask about their credit score or their credit limit?", "question about credit score or credit limit")
q("D2_travel", "clinc", "dev", ["book_flight", "book_hotel", "car_rental"],
  "Does the user want to book a flight, a hotel or a rental car?", "book a flight, a hotel or a rental car")
q("D3_subscription", "abcd", "dev", ["manage_dispute_bill", "manage_extension", "manage_pay_bill", "status_due_amount",
                                      "status_due_date"],
  "Does the customer contact the shop about the bill or the payment of their subscription?", "subscription bill or payment",
  ["status_questions"])
q("D4_student_loan", "cfpb", "dev", ["P:Student loan"], "Is this complaint about a student loan?", "complaint about a student loan")
q("D5_vehicle_loan", "cfpb", "dev", ["P:Vehicle loan or lease"], "Is this complaint about a vehicle loan or a vehicle lease?",
  "complaint about a vehicle loan or lease")
q("D6_get_card", "banking", "dev",
  ["getting_spare_card", "order_physical_card", "get_physical_card", "getting_virtual_card", "get_disposable_virtual_card"],
  "Does the customer want to get or order a card (a physical, virtual or additional card)?", "customer wants to get a card",
  ["card_delivery_estimate", "card_arrival"])

# ---- Hebrew: the same MASSIVE rows in English and in Hebrew. The question text stays in English.
for lang in ("en", "he"):
    q("H1_calendar_" + lang, "massive_" + lang, "hebrew", ["calendar_set", "calendar_query", "calendar_remove"],
      "Is the user asking the assistant to add, check or remove a calendar event or reminder?", "calendar event or reminder",
      ["recommendation_events"])
    q("H2_email_" + lang, "massive_" + lang, "hebrew", ["email_sendemail", "email_query", "email_querycontact", "email_addcontact"],
      "Is the user asking about e-mail or about contacts (send or check e-mail, look up or add a contact)?", "e-mail or contacts")
    q("H3_transport_" + lang, "massive_" + lang, "hebrew",
      ["transport_query", "transport_ticket", "transport_traffic", "transport_taxi"],
      "Is the user asking about transport (trains, tickets, taxis, directions or traffic)?", "transport, tickets, taxi or traffic")
