# Repository editing rules

- Keep prose, comments, and user-facing messages free of emoji and decorative icons.
- In Markdown, other documentation, and comments outside `.tex` files, use periods, commas, or parentheses in place of em and en dashes. Use a plain hyphen for numeric ranges in that prose.
- Write out arrows in prose outside `.tex` files. Use ASCII arrows for diagrams and trees in code blocks and preserve arrows required by code or machine-readable strings.
- In `.tex` files, preserve LaTeX `--` ranges and TikZ `--` and `->` syntax.
- Use precise language. Remove hype and filler, and preserve quoted names and paper titles.
- Keep facts, numbers, citations, commands, paths, links, and license text accurate. Do not invent evidence or claims.
- Use comments to explain why a decision was made. Remove comments that repeat the code.
- Keep AI attribution lines out of commits and files.
- Keep program logic and machine-readable strings intact during style cleanup.
- Treat this as paper reproduction code. Keep results and citations exact.

From the repository root, run this check. Review any matches in protected content without changing that content.

```sh
grep -rnP --binary-files=without-match --exclude-dir=.git --exclude='*.tex' '[\x{2013}\x{2014}\x{2022}\x{2190}-\x{21FF}\x{2600}-\x{27BF}\x{1F000}-\x{1FAFF}\x{FE0F}]' .
```
