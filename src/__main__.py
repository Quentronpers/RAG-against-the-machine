#!/usr/bin/env python3
# ########################################################################### #
#   shebang: 1                                                                #
#                                                          :::      ::::::::  #
#   __main__.py                                          :+:      :+:    :+:  #
#                                                      +:+ +:+         +:+    #
#   By: qdecross <qdecross@student.42lyon.fr>        +#+  +:+       +#+       #
#                                                  +#+#+#+#+#+   +#+          #
#   Created: 2026/06/12 09:05:42 by qdecross            #+#    #+#            #
#   Updated: 2026/06/22 10:47:02 by qdecross           ###   ########.fr      #
#                                                                             #
# ########################################################################### #

import sys
import logging
import fire  # type: ignore[import-untyped]
from .CLI import RAGCLI


def main() -> None:
    try:
        fire.Fire(RAGCLI)

    except KeyboardInterrupt:
        print("\n[!] Program interrupted by user (SIGINT). Exiting...")
        sys.exit(130)

    except Exception as e:
        logging.critical(f"Unhandled fatal error: {e}", exc_info=True)
        print(f"\n[!] A fatal error occurred: {e}")
        print("Please check the logs for more details.")
        sys.exit(1)


if __name__ == "__main__":
    main()
