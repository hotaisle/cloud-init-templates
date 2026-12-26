#!/bin/bash
# Puts the files of the pull requests in prs.txt into this image: fetches them at pinned commits, puts them together in a temporary
# directory and checks every file by SHA-256. Only then are they copied. If anything is missing or differs, no file of the image changes.
set -uo pipefail
D=$(dirname "$(readlink -f "$0")")

not_installed() {
  echo "hotaisle-opt: NOT INSTALLED: $1. No file was changed. This server runs $RUNS." >&2
  rm -rf "$T"
  return 1
}

first_bad() { sha256sum -c "$1" 2> /dev/null | grep -v ': OK$' | head -n 1 | sed 's/: FAILED.*//'; }

prs_of() { grep -Ff - "$D/prs.txt" | cut -d' ' -f2 | paste -sd' '; }

install() {
  RUNS=$1; shift
  local mark=/.hotaisle-${1%%=*} x n root repo a b c f bad
  [ ! -e "$mark.copying" ] || { echo "hotaisle-opt: the copy was interrupted. Remove this container and start a new one." >&2; exit 1; }
  if [ ! -e "$mark" ]; then
    T=$(mktemp -d)
    for x in "$@"; do
      IFS="=" read -r n root <<< "$x"
      mkdir -p "$T/$n/src" "$T/$n/new"; cd "$T/$n"
      read -r _ repo _ < "$D/$n.files"
      { sed 1d "$D/$n.files"; sed -n 's/^get //p' "$D/$n.parts"; } | while read -r a b c; do
        echo "$a  $b/$c" >> src.sum
        printf 'url = "https://raw.githubusercontent.com/%s/%s/%s"\noutput = "src/%s/%s"\n' "$repo" "$b" "$c" "$b" "$c" >> curl.cfg
      done
      curl -sSf --retry 3 --retry-all-errors --connect-timeout 20 --parallel --parallel-max 16 --create-dirs -K curl.cfg
      bad=$(cd src && first_bad ../src.sum)
      [ -z "$bad" ] || { not_installed "$(echo "${bad%%/*}" | prs_of), ${bad#*/} could not be fetched or has another SHA-256"; return; }
      sed 1d "$D/$n.files" | while read -r a b c; do
        echo "$a  $c" >> new.sum
        mkdir -p "$(dirname "new/$c")"; cp "src/$b/$c" "new/$c"
      done
      while read -r a b c; do
        case $a in
          get) ;;
          file) f=$c; echo "$b  $f" >> new.sum; mkdir -p "$(dirname "new/$f")"; : > "new/$f" ;;
          image) sed -n "$b,${c}p" "$root/$f" >> "new/$f" ;;
          *) sed -n "$b,${c}p" "src/$a/$f" >> "new/$f" ;;
        esac
      done < "$D/$n.parts"
      bad=$(cd new && first_bad ../new.sum)
      [ -z "$bad" ] || { not_installed "$(awk -v f="$bad" '$1 == "file" {on = $3 == f} on && length($1) == 40 {print $1}' "$D/$n.parts" | prs_of), $bad does not fit this image"; return; }
    done
    touch "$mark.copying"
    for x in "$@"; do
      IFS="=" read -r n root <<< "$x"
      cp -r "$T/$n/new/." "$root/" || exit 1
    done
    mv "$mark.copying" "$mark"
    rm -rf "$T"
  fi
  echo "hotaisle-opt: installed ${*%%=*}"
}

R=$(python3 -c 'import importlib.util as u; print(u.find_spec("vllm").submodule_search_locations[0])')/..
install "the original image, in which the model does not start" "vllm-needed=$R" && [ "${1:-1}" = "1" ] && install "without the speedups" "vllm-opt=$R"
exit 0
