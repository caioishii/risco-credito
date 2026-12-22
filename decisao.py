def classificar(probabilidade, limiar):
    # Uma probabilidade igual ao limiar já conta como mau pagador
    return "mau pagador" if probabilidade >= limiar else "bom pagador"
