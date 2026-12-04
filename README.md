# Análise de Sentimentos em Português — Projeto Unoesc

Protótipo de PLN que classifica uma avaliação textual como **positiva** ou **negativa**.
Implementado em Python com TF-IDF e Regressão Logística (Scikit-learn).

## Importante sobre o escopo
O código entregue é um protótipo funcional de demonstração treinado com um pequeno conjunto didático embutido. Ele não representa treinamento/validação no corpus completo B2W-Reviews01 e não deve ser apresentado como modelo de produção nem como resultado de avaliação robusta. A etapa de expansão/avaliação com o dataset público está indicada como trabalho futuro.

## Dataset de referência
B2W-Reviews01: mais de 130 mil avaliações em português brasileiro, com texto de review e rating.
Repositório oficial: https://github.com/americanas-tech/b2w-reviews01
Licença descrita no repositório: CC BY-NC-SA 4.0; observar atribuição e uso não comercial.

## Como executar
1. Instale Python 3.10 ou superior.
2. No terminal, dentro da pasta:
   `pip install -r requirements.txt`
3. Execute:
   `python sentiment.py`
4. Digite uma avaliação e pressione Enter. Digite `sair` para encerrar.

## Exemplo
Entrada: `Produto excelente, gostei muito!`
Saída esperada do protótipo: `Sentimento previsto: positivo`

## Método
- Vetorização textual TF-IDF com unigramas e bigramas.
- Classificador LogisticRegression.
- Classes: positivo e negativo.

## Limitações
- Base didática pequena e não representativa; risco de overfitting.
- Não há métricas de generalização reportadas.
- Não classifica sentimento neutro, ironia ou múltiplos aspectos.
- Para trabalho futuro: importar B2W-Reviews01, definir labels por rating (1–2 negativo, 4–5 positivo; excluir 3 neutro), separar treino/teste estratificado e reportar accuracy, precision, recall e F1.

## Autor
Miguel Blodorn Martins — Ciência de Dados e Inteligência Artificial — Unoesc
