"""
Classificador demonstrativo de sentimentos em português.
Para uso acadêmico: este script usa exemplos didáticos pequenos embutidos.
Para avaliação robusta, treine com o dataset B2W-Reviews01 (instruções no README).
"""
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

EXEMPLOS = [
("produto excelente adorei muito","positivo"),("ótima qualidade recomendo","positivo"),
("chegou rápido e funciona perfeitamente","positivo"),("estou muito satisfeito com a compra","positivo"),
("bom produto vale a pena","positivo"),("superou minhas expectativas","positivo"),
("lindo gostei bastante","positivo"),("produto eficiente e ótimo","positivo"),
("excelente custo benefício","positivo"),("compra maravilhosa","positivo"),
("péssima qualidade não recomendo","negativo"),("produto ruim e frágil","negativo"),
("não gostei veio quebrado","negativo"),("demorou muito e chegou errado","negativo"),
("estou decepcionado com a compra","negativo"),("não funciona corretamente","negativo"),
("horrível muito inferior","negativo"),("qualidade muito ruim","negativo"),
("veio com defeito e não vale","negativo"),("experiência desagradável","negativo"),
]

def construir_modelo():
    X = [texto for texto, classe in EXEMPLOS]
    y = [classe for texto, classe in EXEMPLOS]
    modelo = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("classificador", LogisticRegression(max_iter=1000, random_state=42))
    ])
    modelo.fit(X, y)
    return modelo

if __name__ == "__main__":
    modelo = construir_modelo()
    while True:
        frase = input("Digite uma avaliação (ou 'sair'): ").strip()
        if frase.lower() == "sair":
            break
        if not frase:
            print("Digite um texto.")
            continue
        resultado = modelo.predict([frase])[0]
        print("Sentimento previsto:", resultado)
