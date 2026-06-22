# FinNews TinyGPT

Repository ini berisi eksperimen pembuatan model **TinyGPT** (Decoder-only Transformer) menggunakan dataset berita finansial (`corpus.txt`). Eksperimen dilakukan menggunakan tiga metode tokenisasi yang berbeda untuk membandingkan kinerja model dan kualitas teks yang dihasilkan.

## File Utama
- `transformer_blocks.py`: Blok arsitektur dasar Transformer (Self-Attention, Multi-Head Attention, Feed-Forward, LayerNorm).
- `tinygpt_char.py`: Eksperimen 1 - Model menggunakan **Character-Level Tokenizer**.
- `tinygpt_word.py`: Eksperimen 2 - Model menggunakan **Word-Level Tokenizer** (split by whitespace).
- `tinygpt.py`: Eksperimen 3 - Model menggunakan **SentencePiece BPE Tokenizer** (subword).
- `corpus.txt`: Dataset teks yang digunakan (100 baris berita finansial terkait pasar minyak bumi dan geopolitik).

## Ringkasan Hasil Eksperimen

| Eksperimen | Tokenizer | Vocab Size | Epochs | Loss Akhir | Kualitas Teks Hasil Generasi |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Eksperimen 1** | Character-Level | 78 | 1500 | ~1.00 | Ejaan berantakan (model kesulitan merakit huruf menjadi kata utuh). |
| **Eksperimen 2** | Word-Level | 1097 | 1500 | ~0.16 | Sangat koheren karena model cenderung menghafal urutan kata (*overfitting*). |
| **Eksperimen 3** | SentencePiece BPE | 400 | 2500 | ~0.39 | Cukup koheren dengan kombinasi subword, menawarkan keseimbangan generalisasi yang baik. |

---
*Dibuat untuk tugas mata kuliah PDM (Pemrosesan Data Massal/Natural Language Processing).*
