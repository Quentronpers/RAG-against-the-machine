#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   __main__.py                                          :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/12 09:05:42 by qdecross            #+#    #+#            #
#   Updated: 2026/06/22 10:38:10 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import fire  # type: ignore[import-untyped]
from .CLI import RAGCLI


def main() -> None:
    fire.Fire(RAGCLI)


if __name__ == "__main__":
    main()
