# ########################################################################### #
#   shebang: 0                                                                #
#                                                          :::      ::::::::  #
#   RetrievalSystem.py                                   :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/16 14:53:14 by qdecross            #+#    #+#            #
#   Updated: 2026/06/16 14:55:16 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import pickle

class RetrievalSystem:
    """
    Système de recherche pour récupérer les snippets pertinents 
    à partir de l'index BM25 sauvegardé.
    """

    def __init__(self, index_path: str):
        """
        Charge l'index BM25 depuis le disque.
        """
        self.index = pickle.load(index_path)


    def search(self, query: str, k: int = 5) -> list[dict]:
        """
        Recherche les k fragments les plus pertinents pour une requête donnée.

        Args:
            query (str): La question de l'utilisateur.
            k (int): Nombre de résultats à retourner.

        Returns:
            list[dict]: Liste de dictionnaires contenant le chemin du fichier,
                        les indices (first/last character) et le contenu.
        """
        # TODO: 
        # 1. Prétraiter la requête (tokenisation si nécessaire).
        # 2. Utiliser le retriever chargé pour obtenir les scores.
        # 3. Formater les résultats pour inclure les métadonnées requises 
        #    (chemin, indices).
        return []