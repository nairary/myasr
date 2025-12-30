def _norm_text(x) -> str:
    if x is None:
        return ""
    return str(x)


def calc_cer(target_text, predicted_text) -> float:
    target_text = _norm_text(target_text)
    predicted_text = _norm_text(predicted_text)

    if len(target_text) == 0:
        return 0.0 if len(predicted_text) == 0 else 1.0

    distance = _levenshtein_distance(target_text, predicted_text)
    return distance / len(target_text)


def calc_wer(target_text, predicted_text) -> float:
    target_text = _norm_text(target_text)
    predicted_text = _norm_text(predicted_text)

    target_words = target_text.split()
    predicted_words = predicted_text.split()

    if len(target_words) == 0:
        return 0.0 if len(predicted_words) == 0 else 1.0

    distance = _levenshtein_distance(target_words, predicted_words)
    return distance / len(target_words)


def _levenshtein_distance(seq1, seq2):
    """
    Calculate Levenshtein distance between two sequences.
    
    Uses dynamic programming. Works for both strings (CER) and lists (WER).
    
    Args:
        seq1: first sequence (str or list)
        seq2: second sequence (str or list)
    
    Returns:
        int: Levenshtein distance (minimum number of edits)
    """
    len1, len2 = len(seq1), len(seq2)
    
    # Создаем матрицу (len1+1) x (len2+1)
    dp = [[0] * (len2 + 1) for _ in range(len1 + 1)]
    
    # Инициализация: расстояние от пустой строки
    for i in range(len1 + 1):
        dp[i][0] = i  # удалить все символы из seq1
    for j in range(len2 + 1):
        dp[0][j] = j  # вставить все символы из seq2
    
    # Заполняем матрицу
    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            if seq1[i - 1] == seq2[j - 1]:
                # Символы совпадают - берем из диагонали без изменений
                dp[i][j] = dp[i - 1][j - 1]
            else:
                # Символы не совпадают - минимум из трех операций
                dp[i][j] = min(
                    dp[i - 1][j] + 1,      # deletion (удаление)
                    dp[i][j - 1] + 1,      # insertion (вставка)
                    dp[i - 1][j - 1] + 1   # substitution (замена)
                )
    
    return dp[len1][len2]
