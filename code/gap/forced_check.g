# Checks: the 1540 conjugates of 19:6 and 2926 conjugates of S3xD10 cover every element of J1
# except those of order 7 and 11; each C7 lies in exactly two 2^3:7:3, each C11 in exactly two L2(11).
tom := TableOfMarks("J1");; G := UnderlyingGroup(tom);;
mx := MaximalSubgroupsTom(tom);; reps := List(mx[1], i -> RepresentativeTom(tom, i));;
Print("maximal subgroup orders ", List(reps, Size), " indices ", mx[2], "\n");
conjs := function(K) local t; t := RightTransversal(G, Normalizer(G,K)); return List(t, g->K^g); end;;
F19 := First(reps, h->Size(h)=114);; S := First(reps, h->Size(h)=60);;
els := AsSSortedList(G);; cov := BlistList([1..Length(els)], []);;
for K in Concatenation(conjs(F19), conjs(S)) do for x in K do cov[PositionSorted(els, x)] := true; od; od;
Print("uncovered element orders: ", Collected(List(Filtered([1..Length(els)], i -> not cov[i]), i -> Order(els[i]))), "\n");
for pr in [[168,7],[660,11]] do
  K := First(reps, h->Size(h)=pr[1]);; Ks := conjs(K);; P := SylowSubgroup(G, pr[2]);;
  syl := List(RightTransversal(G, Normalizer(G,P)), g->P^g);;
  Print("C", pr[2], ": ", Length(syl), " subgroups, containment counts ", Collected(List(syl, Q -> Number(Ks, X -> IsSubset(X, Q)))), "\n");
od;
QUIT;
