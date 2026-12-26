tom := TableOfMarks("J1");; G := UnderlyingGroup(tom);;
mx := MaximalSubgroupsTom(tom);; reps := List(mx[1], i -> RepresentativeTom(tom, i));;
H := First(reps, h -> Size(h)=168);; L := First(reps, h->Size(h)=660);;
conjs := function(K) local t; t := RightTransversal(G, Normalizer(G,K)); return List(t, g->K^g); end;;
Hs := conjs(H);; Ls := conjs(L);;
Read("I7.g"); Read("I11.g");
# sanity: independence = no Sylow-p subgroup inside two chosen ones
chk := function(Ks, I, p) local P, syl, S, c; P := SylowSubgroup(G,p);
  syl := List(RightTransversal(G, Normalizer(G,P)), g->P^g);
  for S in syl do c := Number(I, j -> IsSubset(Ks[j], S)); if c > 1 then return false; fi; od; return true; end;;
Print("independent: ", chk(Hs, I7, 7), " ", chk(Ls, I11, 11), "\n");
F := First(reps, h->Size(h)=114);; S := First(reps, h->Size(h)=60);;
cover := Concatenation(conjs(F), conjs(S), Hs{Difference([1..1045], I7)}, Ls{Difference([1..266], I11)});;
Print("cover size ", Length(cover), "\n");
PrintTo("cover_gens.txt", "coverGens := ", List(cover, K -> List(SmallGeneratingSet(K), g -> ListPerm(g, 266))), ";;\n");
PrintTo("j1_gens.txt", "j1Gens := ", List(GeneratorsOfGroup(G), g -> ListPerm(g,266)), ";;\n");
QUIT;
