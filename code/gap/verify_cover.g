# Independent check: J1 (degree-266 rep from GAP TomLib) is the union of the listed proper subgroups.
Read("j1_gens.txt"); Read("cover_gens.txt");
G := Group(List(j1Gens, PermList));;
Print("|G| = ", Size(G), ", simple: ", IsSimple(G), ", is J1: ", IsomorphismTypeInfoFiniteSimpleGroup(G).name, "\n");
els := AsSSortedList(G);; cov := BlistList([1..Length(els)], []);; nsub := 0;; maxsz := 0;;
for gens in coverGens do
  K := Group(List(gens, PermList), ());
  if not IsSubset(G, K) or Size(K) = Size(G) then Print("BAD subgroup\n"); fi;
  nsub := nsub + 1; maxsz := Maximum(maxsz, Size(K));
  for x in K do cov[PositionSorted(els, x)] := true; od;
od;
Print("subgroups: ", nsub, ", largest order: ", maxsz, ", covered: ", SizeBlist(cov), " of ", Length(els), "\n");
QUIT;
