tom := TableOfMarks("J1");; G := UnderlyingGroup(tom);;
mx := MaximalSubgroupsTom(tom);; reps := List(mx[1], i -> RepresentativeTom(tom, i));;
H := First(reps, h -> Size(h)=168);; L := First(reps, h->Size(h)=660);;
conjs := function(K) local t; t := RightTransversal(G, Normalizer(G,K)); return List(t, g->K^g); end;;
Hs := conjs(H);; Ls := conjs(L);;
for pr in [[Hs,"7"],[Ls,"11"]] do
  K := pr[1]; nn := Length(K);
  A := Action(G, K, OnPoints);; hom := ActionHomomorphism(G, K, OnPoints);;
  S0 := Stabilizer(A, 1);;
  PrintTo(Concatenation("stab", pr[2], ".txt"), List(Elements(S0), g -> ListPerm(g, nn)), "\n");
  cr := List([1..nn], i -> ListPerm(RepresentativeAction(A, i, 1), nn));;
  PrintTo(Concatenation("cosrep", pr[2], ".txt"), cr, "\n");
  # check consistency with exported gens
od;
QUIT;
