"""Writes negation.jsonl. Sentence pairs written for this test. In each pair the first sentence says there is a problem now, the
second says there is none. Group A: the negation is in the problem sentence. Group B: it is in the no-problem sentence."""
import json, os
EN_A = [
 ("My parcel has not arrived.", "My parcel has arrived."),
 ("I did not get the refund you promised.", "I got the refund you promised."),
 ("The new password does not work.", "The new password works."),
 ("I cannot log in to my account.", "I can log in to my account again."),
 ("The technician did not come this morning.", "The technician came this morning."),
 ("My card was not accepted at the shop.", "My card was accepted at the shop."),
 ("The invoice you sent is not correct.", "The invoice you sent is correct."),
 ("Nobody answered my question.", "Somebody answered my question."),
 ("The internet connection is not stable.", "The internet connection is stable."),
 ("The discount was not applied to my order.", "The discount was applied to my order."),
 ("The screen does not turn on.", "The screen turns on."),
 ("I have not received the confirmation e-mail.", "I have received the confirmation e-mail."),
 ("The shoes you sent do not fit.", "The shoes you sent fit well."),
 ("You did not cancel my subscription as I asked.", "You cancelled my subscription as I asked."),
 ("The replacement part is not in the box.", "The replacement part is in the box."),
 ("The heating is not working since yesterday.", "The heating is working since yesterday."),
 ("My balance was not updated after the deposit.", "My balance was updated after the deposit."),
 ("The support agent was not helpful at all.", "The support agent was very helpful."),
 ("The update did not fix the error.", "The update fixed the error."),
 ("The room was not clean when we arrived.", "The room was clean when we arrived."),
]
EN_B = [
 ("The app still crashes when I open it.", "The app no longer crashes when I open it."),
 ("There is a mistake in my bill.", "There is no mistake in my bill."),
 ("I was charged twice for the same order.", "I was not charged twice for the same order."),
 ("The delivery is late again.", "The delivery is not late this time."),
 ("The washing machine makes a loud noise.", "The washing machine does not make a loud noise any more."),
 ("My account is blocked.", "My account is not blocked any more."),
 ("The box was damaged when it came.", "The box was not damaged when it came."),
 ("The website is slow today.", "The website is not slow today."),
 ("I have a complaint about the service.", "I have no complaint about the service."),
 ("The phone overheats while charging.", "The phone does not overheat while charging."),
 ("Two items are missing from my order.", "No items are missing from my order."),
 ("The line drops during every call.", "The line did not drop during any call."),
 ("I waited two hours for an answer.", "I did not have to wait for an answer."),
 ("You added a hidden fee to my contract.", "You did not add any hidden fee to my contract."),
 ("The coffee machine leaks.", "The coffee machine does not leak any more."),
 ("I am having trouble with the payment page.", "I am not having any trouble with the payment page."),
 ("The payment failed again.", "The payment did not fail this time."),
 ("The driver left my package in the rain.", "The driver did not leave my package in the rain."),
 ("Your last message confused me.", "Your last message did not confuse me."),
 ("The jacket has a stain on the sleeve.", "The jacket has no stain on the sleeve."),
]
HE_A = [
 ("החבילה שלי לא הגיעה.", "החבילה שלי הגיעה."),
 ("לא קיבלתי את ההחזר שהבטחתם.", "קיבלתי את ההחזר שהבטחתם."),
 ("הסיסמה החדשה לא עובדת.", "הסיסמה החדשה עובדת."),
 ("אני לא מצליח להיכנס לחשבון שלי.", "אני מצליח להיכנס לחשבון שלי."),
 ("הטכנאי לא הגיע הבוקר.", "הטכנאי הגיע הבוקר."),
 ("הכרטיס שלי לא התקבל בחנות.", "הכרטיס שלי התקבל בחנות."),
 ("החשבונית ששלחתם לא נכונה.", "החשבונית ששלחתם נכונה."),
 ("אף אחד לא ענה לשאלה שלי.", "מישהו ענה לשאלה שלי."),
 ("המסך לא נדלק.", "המסך נדלק."),
 ("העדכון לא תיקן את התקלה.", "העדכון תיקן את התקלה."),
]
HE_B = [
 ("האפליקציה עדיין קורסת כשאני פותח אותה.", "האפליקציה כבר לא קורסת כשאני פותח אותה."),
 ("יש טעות בחשבון שלי.", "אין טעות בחשבון שלי."),
 ("חייבתם אותי פעמיים על אותה הזמנה.", "לא חייבתם אותי פעמיים על אותה הזמנה."),
 ("המשלוח מאחר שוב.", "המשלוח לא מאחר הפעם."),
 ("החשבון שלי חסום.", "החשבון שלי כבר לא חסום."),
 ("הקופסה הגיעה פגומה.", "הקופסה לא הגיעה פגומה."),
 ("האתר איטי היום.", "האתר לא איטי היום."),
 ("חסרים שני פריטים בהזמנה שלי.", "לא חסרים פריטים בהזמנה שלי."),
 ("התשלום נכשל שוב.", "התשלום לא נכשל הפעם."),
 ("מכונת הקפה דולפת.", "מכונת הקפה כבר לא דולפת."),
]
out = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "negation.jsonl"), "w", encoding="utf-8")
for lang, grp, pairs in (("en", "A", EN_A), ("en", "B", EN_B), ("he", "A", HE_A), ("he", "B", HE_B)):
    for i, (p, n) in enumerate(pairs):
        for y, t in ((1, p), (0, n)):
            out.write(json.dumps(dict(lang=lang, group=grp, pair=f"{lang}{grp}{i}", y=y, text=t), ensure_ascii=False) + "\n")
