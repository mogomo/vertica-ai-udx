"""Reference vectors for the tests, made without our code: Hugging Face tokenizers and ONNX Runtime in Python.

  pip install tokenizers==0.23.3 onnxruntime==1.32.0 numpy
  python3 make_reference.py ../../models/e5-small.model ../../third_party/download reference_e5-small.txt.gz

The file holds id, text, vector; 0x01 between the fields, 0x02 after a row. One text in one call of the model.
"""
import gzip
import sys

import numpy as np
import onnxruntime
import tokenizers

SENTENCES = {
    "en": ["The printer does not work after the update.", "I want to cancel my contract, this is the third time I call.",
           "Thank you, the problem is solved!", "My parcel arrived broken.", "Please refund the second payment.",
           "I cannot log in to my account.", "When will the technician come?", "The invoice is wrong again.",
           "Great service, very friendly people.", "Let me speak to a person."],
    "de": ["Der Drucker funktioniert nach dem Update nicht.", "Ich möchte meinen Vertrag kündigen.", "Danke, das Problem ist gelöst!",
           "Mein Paket kam beschädigt an.", "Bitte erstatten Sie die zweite Zahlung.", "Ich kann mich nicht anmelden.",
           "Wann kommt der Techniker?", "Die Rechnung ist schon wieder falsch.", "Toller Service, sehr nette Leute.",
           "Ich möchte mit einem Menschen sprechen."],
    "fr": ["L'imprimante ne marche plus depuis la mise à jour.", "Je veux résilier mon contrat.", "Merci, le problème est réglé !",
           "Mon colis est arrivé cassé.", "Remboursez le deuxième paiement, s'il vous plaît.", "Je n'arrive pas à me connecter.",
           "Quand viendra le technicien ?", "La facture est encore fausse.", "Très bon service, des gens aimables.",
           "Je veux parler à une personne."],
    "es": ["La impresora no funciona después de la actualización.", "Quiero cancelar mi contrato.", "¡Gracias, el problema está resuelto!",
           "Mi paquete llegó roto.", "Por favor, devuelvan el segundo pago.", "No puedo entrar en mi cuenta.",
           "¿Cuándo viene el técnico?", "La factura está mal otra vez.", "Muy buen servicio.", "Quiero hablar con una persona."],
    "pt": ["A impressora não funciona depois da atualização.", "Quero cancelar o meu contrato.", "Obrigado, o problema está resolvido!",
           "A encomenda chegou partida.", "Devolvam o segundo pagamento, por favor.", "Não consigo entrar na minha conta.",
           "Quando vem o técnico?", "A fatura está errada outra vez.", "Ótimo serviço.", "Quero falar com uma pessoa."],
    "ru": ["Принтер не работает после обновления.", "Я хочу расторгнуть договор.", "Спасибо, проблема решена!", "Посылка пришла сломанной.",
           "Верните, пожалуйста, второй платёж.", "Я не могу войти в свой аккаунт.", "Когда придёт техник?", "Счёт снова неправильный.",
           "Отличный сервис.", "Я хочу поговорить с человеком."],
    "he": ["המדפסת לא עובדת אחרי העדכון.", "אני רוצה לבטל את החוזה שלי.", "תודה, הבעיה נפתרה!", "החבילה הגיעה שבורה.",
           "בבקשה תחזירו את התשלום השני.", "אני לא מצליח להיכנס לחשבון.", "מתי מגיע הטכנאי?", "החשבונית שוב לא נכונה.",
           "שירות מצוין, אנשים נחמדים מאוד.", "אני רוצה לדבר עם בן אדם."],
    "ar": ["الطابعة لا تعمل بعد التحديث.", "أريد إلغاء عقدي.", "شكرا، تم حل المشكلة!", "وصل الطرد مكسورا.", "أرجو إعادة الدفعة الثانية.",
           "لا أستطيع الدخول إلى حسابي.", "متى يأتي الفني؟", "الفاتورة خاطئة مرة أخرى.", "خدمة ممتازة.", "أريد التحدث مع شخص."],
    "ja": ["更新後、プリンターが動きません。", "契約を解約したいです。", "ありがとう、問題は解決しました！", "荷物が壊れて届きました。", "二回目の支払いを返金してください。",
           "アカウントにログインできません。", "技術者はいつ来ますか？", "請求書がまた間違っています。", "素晴らしいサービスです。", "人と話したいです。"],
    "zh": ["更新后打印机无法使用。", "我想取消我的合同。", "谢谢，问题解决了！", "包裹到的时候已经坏了。", "请退还第二笔付款。", "我无法登录我的账户。", "技术员什么时候来？",
           "账单又错了。", "服务很好。", "我想和真人说话。"],
    "ko": ["업데이트 후 프린터가 작동하지 않습니다.", "계약을 해지하고 싶습니다.", "감사합니다, 문제가 해결되었습니다!", "소포가 파손된 채 도착했습니다.",
           "두 번째 결제를 환불해 주세요.", "계정에 로그인할 수 없습니다.", "기사님은 언제 오나요?", "청구서가 또 틀렸습니다.", "훌륭한 서비스입니다.", "사람과 이야기하고 싶습니다."],
    "tr": ["Yazıcı güncellemeden sonra çalışmıyor.", "Sözleşmemi iptal etmek istiyorum.", "Teşekkürler, sorun çözüldü!", "Paketim kırık geldi.",
           "Lütfen ikinci ödemeyi iade edin.", "Hesabıma giremiyorum.", "Teknisyen ne zaman gelecek?", "Fatura yine yanlış.",
           "Harika hizmet.", "Bir insanla konuşmak istiyorum."],
    "hi": ["अपडेट के बाद प्रिंटर काम नहीं कर रहा है।", "मैं अपना अनुबंध रद्द करना चाहता हूँ।", "धन्यवाद, समस्या हल हो गई!", "मेरा पार्सल टूटा हुआ आया।",
           "कृपया दूसरा भुगतान वापस करें।", "मैं अपने खाते में लॉग इन नहीं कर पा रहा हूँ।", "तकनीशियन कब आएगा?", "बिल फिर से गलत है।", "बहुत अच्छी सेवा।",
           "मैं किसी इंसान से बात करना चाहता हूँ।"],
    "th": ["เครื่องพิมพ์ไม่ทำงานหลังจากอัปเดต", "ฉันต้องการยกเลิกสัญญา", "ขอบคุณ ปัญหาได้รับการแก้ไขแล้ว", "พัสดุมาถึงแบบเสียหาย", "กรุณาคืนเงินครั้งที่สอง",
           "ฉันเข้าสู่ระบบไม่ได้", "ช่างจะมาเมื่อไหร่", "ใบแจ้งหนี้ผิดอีกแล้ว", "บริการดีมาก", "ฉันอยากคุยกับคน"],
}
SPECIAL = [  # bytes, because some are not valid UTF-8
    b"", b" ", b"x", b"ok", b"   leading and   many spaces  ", b"Tab\tand\nline", b"UPPER lower MiXeD", b"1234567890" * 20, b"a" * 3000,
    b"C:\\temp\\file.txt, 50% off; see http://example.com/a?b=c&d=e", b"<s> </s> <pad> <unk> <mask>", b"[CLS] [SEP] [PAD]", b"!!! ??? ...",
    "😀 emoji 👩‍👩‍👧 family".encode(), "ＦＵＬＬ ｗｉｄｔｈ".encode(), "e\u0301 combining".encode(), "\u200b zero width \ufeff".encode(),
    b"bad byte \xff here", b"cut character \xe2\x82", b"\xc3\x28 wrong pair", b"\xed\xa0\x80 surrogate", b"\x80\x80\x80\x80",
    b"long text " * 7000, "長い文章です。".encode() * 5000,  # over 64,000 bytes
]


def main():
    description, folder, out = sys.argv[1:]
    name = description.split("/")[-1][: -len(".model")]
    info = {}
    for line in open(description, encoding="utf-8"):
        if "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            info[key.strip()] = value.strip()
    prefix = info["prefix"].strip('"')

    texts = [s.encode() for group in SENTENCES.values() for s in group]
    # Longer texts: 2, 4, 8 or 16 sentences of one language.
    groups = list(SENTENCES.values())
    texts += [" ".join((g * 2)[: 2 << (i % 4)]).encode() for i, g in enumerate(groups * 3)][:36]
    texts += SPECIAL
    tokenizer = tokenizers.Tokenizer.from_file(f"{folder}/{name}.tokenizer.json")
    tokenizer.no_padding()
    tokenizer.enable_truncation(int(info["max_tokens"]))
    session = onnxruntime.InferenceSession(f"{folder}/{name}.original.onnx", providers=["CPUExecutionProvider"])
    inputs = [i.name for i in session.get_inputs()]
    with gzip.GzipFile(out, "wb", mtime=0) as file:
        for i, text in enumerate(texts):
            ids = np.array([tokenizer.encode(prefix + text.decode("utf-8", "replace")).ids], np.int64)
            feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
            tokens = session.run(None, {k: feed[k] for k in inputs})[0][0]
            v = tokens.mean(0) if info["pooling"] == "mean" else tokens[0]
            if info["normalize"] == "yes":
                v = v / np.linalg.norm(v)
            file.write(b"%d\x01%s\x01[%s]\x02" % (i, text, ",".join("%.7f" % x for x in v).encode()))
    print(len(texts), "texts")


main()
