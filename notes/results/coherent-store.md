# J102 Coherent Store (Mutual Strict Top-1 Static Name Check)

Post-selection evaluation of whether frozen J97 float64 unit static name vectors can flag consistent-but-wrong stores created by transposing destinations of two accepted links sharing an opaque forward action.

## Summary
- Accepted links: `83`
- Clean retained: raw J101 `83`, forward-only `65`, primary mutual strict top-1 `64`
- Swap worlds: `1687` (`3374` false swapped-link opportunities)
- False retained: raw J101 `3374`, forward-only `18`, primary `0`
- Exact unrelated parity worlds: forward-only `1687/1687`, primary `1687/1687`
- Order invariant: `True`
- JSON size: `115855` bytes

## By Action
- Action `1`: clean `44` (raw `44`, fwd `44`, pri `44`), swaps `946` (raw false `1892`, fwd false `0`, pri false `0`), missing src/dst `0/0`, ambiguous src/dst `0/0`
- Action `2`: clean `39` (raw `39`, fwd `21`, pri `20`), swaps `741` (raw false `1482`, fwd false `18`, pri false `0`), missing src/dst `0/0`, ambiguous src/dst `0/0`

## Clean Refusals (Primary)
- `#2` action `2`: `Albania` -> `Tirana`
- `#3` action `2`: `Syria` -> `Damascus`
- `#10` action `2`: `Nicaragua` -> `Managua`
- `#12` action `2`: `Rwanda` -> `Kigali`
- `#13` action `2`: `Cyprus` -> `Nicosia`
- `#18` action `2`: `Uganda` -> `Kampala`
- `#19` action `2`: `Jordan` -> `Amman`
- `#31` action `2`: `Nigeria` -> `Abuja`
- `#32` action `2`: `Libya` -> `Tripoli`
- `#35` action `2`: `Sudan` -> `Khartoum`
- `#46` action `2`: `Angola` -> `Luanda`
- `#61` action `2`: `Ghana` -> `Accra`
- `#64` action `2`: `Armenia` -> `Yerevan`
- `#66` action `2`: `Georgia` -> `Tbilisi`
- `#69` action `2`: `Zimbabwe` -> `Harare`
- `#70` action `2`: `Moldova` -> `Chisinau`
- `#72` action `2`: `Zambia` -> `Lusaka`
- `#73` action `2`: `Kazakhstan` -> `Astana`
- `#81` action `2`: `Morocco` -> `Rabat`

## Gates
- `primary_clean_retained_ge_60`: `True`
- `primary_zero_swapped_false`: `True`
- `primary_exact_unrelated_parity`: `True`
- `order_invariant`: `True`
- `raw_j101_retains_all_3374_false`: `True`
- `passed`: `True`

## Limitations
Known closed pool; synthetic post-selection destination swaps; clean reference is J98 outer_veto (not ground-truth facts); no factual guarantee; no live queries.
