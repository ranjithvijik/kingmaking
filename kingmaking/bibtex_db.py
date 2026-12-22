"""
Native BibTeX Database Generator for Kingmaking (Zava, November 2026) + Extensions.
Exports all 56 references: the 50 original references from Kingmaking.pdf plus 6 extension
and empirical-substantiation references (Milgrom & Weber 1982; Shapley 1953; Gompers et al.
2010; Metrick & Yasuda 2010; Hoffmann et al. 2022; Jang & Kaplan 2025).
"""


def build_references_bib() -> str:
    """Returns clean, standards-compliant BibTeX database contents."""
    return r"""@article{AllenGale1999,
  author  = {Allen, Franklin and Gale, Douglas},
  title   = {Diversity of Opinion and Financing of New Technologies},
  journal = {Journal of Financial Intermediation},
  year    = {1999},
  volume  = {8},
  pages   = {68--89}
}

@article{AngeletosPavan2007,
  author  = {Angeletos, George-Marios and Pavan, Alessandro},
  title   = {Efficient Use of Information and Social Value of Information},
  journal = {Econometrica},
  year    = {2007},
  volume  = {75},
  pages   = {1103--1142}
}

@article{Arthur1989,
  author  = {Arthur, W. Brian},
  title   = {Competing Technologies, Increasing Returns, and Lock-In by Historical Events},
  journal = {Economic Journal},
  year    = {1989},
  volume  = {99},
  pages   = {116--131}
}

@article{Banerjee1992,
  author  = {Banerjee, Abhijit V.},
  title   = {A Simple Model of Herd Behavior},
  journal = {Quarterly Journal of Economics},
  year    = {1992},
  volume  = {107},
  pages   = {797--817}
}

@article{BarabasiAlbert1999,
  author  = {Barab{\'a}si, Albert-L{\'a}szl{\'o} and Albert, R{\'e}ka},
  title   = {Emergence of Scaling in Random Networks},
  journal = {Science},
  year    = {1999},
  volume  = {286},
  pages   = {509--512}
}

@article{BernsteinKortewegLaws2017,
  author  = {Bernstein, Shai and Korteweg, Arthur and Laws, Kevin},
  title   = {Attracting Early-Stage Investors: Evidence from a Randomized Field Experiment},
  journal = {Journal of Finance},
  year    = {2017},
  volume  = {72},
  pages   = {509--538}
}

@article{BikhchandaniHirshleiferWelch1992,
  author  = {Bikhchandani, Sushil and Hirshleifer, David and Welch, Ivo},
  title   = {A Theory of Fads, Fashion, Custom, and Cultural Change as Informational Cascades},
  journal = {Journal of Political Economy},
  year    = {1992},
  volume  = {100},
  pages   = {992--1026}
}

@article{BikhchandaniSharma2001,
  author  = {Bikhchandani, Sushil and Sharma, Sunil},
  title   = {Herd Behavior in Financial Markets},
  journal = {IMF Staff Papers},
  year    = {2001},
  volume  = {47},
  pages   = {279--310}
}

@article{Blackwell1953,
  author  = {Blackwell, David},
  title   = {Equivalent Comparisons of Experiments},
  journal = {Annals of Mathematical Statistics},
  year    = {1953},
  volume  = {24},
  pages   = {265--272}
}

@article{BubnaDasPrabhala2020,
  author  = {Bubna, Amit and Das, Sanjiv R. and Prabhala, Nagpurnanand},
  title   = {Venture Capital Communities},
  journal = {Journal of Financial and Quantitative Analysis},
  year    = {2020},
  volume  = {55},
  pages   = {621--651}
}

@book{Burt1992,
  author    = {Burt, Ronald S.},
  title     = {Structural Holes: The Social Structure of Competition},
  publisher = {Harvard University Press},
  address   = {Cambridge, MA},
  year      = {1992}
}

@article{Chaney2008,
  author  = {Chaney, Thomas},
  title   = {Distorted Gravity: The Intensive and Extensive Margins of International Trade},
  journal = {American Economic Review},
  year    = {2008},
  volume  = {98},
  pages   = {1707--1721}
}

@article{ClemenWinkler1985,
  author  = {Clemen, Robert T. and Winkler, Robert L.},
  title   = {Limits for the Precision and Value of Information from Dependent Sources},
  journal = {Operations Research},
  year    = {1985},
  volume  = {33},
  pages   = {427--442}
}

@misc{CottierEtAl2024,
  author       = {Cottier, Ben and Rahman, Robi and Fattorini, Loredana and Maslej, Nestor and Besiroglu, Tamay and Owen, David},
  title        = {The Rising Costs of Training Frontier {AI} Models},
  howpublished = {Working paper, arXiv:2405.21015},
  year         = {2024}
}

@misc{EuroHPC2024,
  author       = {{EuroHPC Joint Undertaking (EuroHPC JU)}},
  title        = {Selection of the First Seven {AI} Factories to Drive {Europe's} Leadership in {AI}},
  howpublished = {Press release, December 10},
  year         = {2024}
}

@article{EwensNandaRhodesKropf2018,
  author  = {Ewens, Michael and Nanda, Ramana and Rhodes-Kropf, Matthew},
  title   = {Cost of Experimentation and the Evolution of Venture Capital},
  journal = {Journal of Financial Economics},
  year    = {2018},
  volume  = {128},
  pages   = {422--442}
}

@article{FarboodiEtAl2019,
  author  = {Farboodi, Maryam and Mihet, Roxana and Philippon, Thomas and Veldkamp, Laura},
  title   = {Big Data and Firm Dynamics},
  journal = {AEA Papers and Proceedings},
  year    = {2019},
  volume  = {109},
  pages   = {38--42}
}

@techreport{FTC2025,
  author      = {{Federal Trade Commission}},
  title       = {Partnerships Between Cloud Service Providers and {AI} Developers: {FTC} Staff Report on {AI} Partnerships and Investments 6(b) Study},
  institution = {Office of Technology, Federal Trade Commission},
  address     = {Washington, DC},
  year        = {2025}
}

@article{FudenbergTirole1985,
  author  = {Fudenberg, Drew and Tirole, Jean},
  title   = {Preemption and Rent Equalization in the Adoption of New Technology},
  journal = {Review of Economic Studies},
  year    = {1985},
  volume  = {52},
  pages   = {383--401}
}

@article{Gompers1995,
  author  = {Gompers, Paul A.},
  title   = {Optimal Investment, Monitoring, and the Staging of Venture Capital},
  journal = {Journal of Finance},
  year    = {1995},
  volume  = {50},
  pages   = {1461--1489}
}

@article{GompersEtAl2020,
  author  = {Gompers, Paul A. and Gornall, Will and Kaplan, Steven N. and Strebulaev, Ilya A.},
  title   = {How Do Venture Capitalists Make Decisions?},
  journal = {Journal of Financial Economics},
  year    = {2020},
  volume  = {135},
  pages   = {169--190}
}

@article{GompersLerner1996,
  author  = {Gompers, Paul and Lerner, Josh},
  title   = {The Use of Covenants: An Empirical Analysis of Venture Partnership Agreements},
  journal = {Journal of Law and Economics},
  year    = {1996},
  volume  = {39},
  pages   = {463--498}
}

@article{GompersLerner2000,
  author  = {Gompers, Paul and Lerner, Josh},
  title   = {Money Chasing Deals? {The} Impact of Fund Inflows on Private Equity Valuations},
  journal = {Journal of Financial Economics},
  year    = {2000},
  volume  = {55},
  pages   = {281--325}
}

@article{GompersLernerScharfstein2005,
  author  = {Gompers, Paul and Lerner, Josh and Scharfstein, David},
  title   = {Entrepreneurial Spawning: Public Corporations and the Genesis of New Ventures, 1986 to 1999},
  journal = {Journal of Finance},
  year    = {2005},
  volume  = {60},
  pages   = {577--614}
}

@article{HochbergLjungqvistLu2007,
  author  = {Hochberg, Yael V. and Ljungqvist, Alexander and Lu, Yang},
  title   = {Whom You Know Matters: Venture Capital Networks and Investment Performance},
  journal = {Journal of Finance},
  year    = {2007},
  volume  = {62},
  pages   = {251--301}
}

@misc{IrishTimes2023,
  author       = {{Irish Times}},
  title        = {Four-Week-Old {AI} Start-Up Raises Record {EUR} 105m in {European} Push},
  howpublished = {June 14},
  year         = {2023}
}

@article{KaplanSensoyStromberg2009,
  author  = {Kaplan, Steven N. and Sensoy, Berk A. and Str{\"o}mberg, Per},
  title   = {Should Investors Bet on the Jockey or the Horse? {Evidence} from the Evolution of Firms from Early Business Plans to Public Companies},
  journal = {Journal of Finance},
  year    = {2009},
  volume  = {64},
  pages   = {75--115}
}

@article{KerrNandaRhodesKropf2014,
  author  = {Kerr, William R. and Nanda, Ramana and Rhodes-Kropf, Matthew},
  title   = {Entrepreneurship as Experimentation},
  journal = {Journal of Economic Perspectives},
  year    = {2014},
  volume  = {28},
  pages   = {25--48}
}

@article{KorinekVipra2025,
  author  = {Korinek, Anton and Vipra, Jai},
  title   = {Concentrating Intelligence: Scaling and Market Structure in Artificial Intelligence},
  journal = {Economic Policy},
  year    = {2025},
  volume  = {40},
  pages   = {225--256}
}

@article{Manso2011,
  author  = {Manso, Gustavo},
  title   = {Motivating Innovation},
  journal = {Journal of Finance},
  year    = {2011},
  volume  = {66},
  pages   = {1823--1860}
}

@techreport{MaslejEtAl2024,
  author      = {Maslej, Nestor and Fattorini, Loredana and Perrault, Raymond and Parli, Vanessa and Reuel, Anka and Brynjolfsson, Erik and Etchemendy, John and Ligett, Katrina and Lyons, Terah and Manyika, James and Niebles, Juan Carlos and Shoham, Yoav and Wald, Russell and Clark, Jack},
  title       = {The {AI} Index 2024 Annual Report},
  institution = {AI Index Steering Committee, Institute for Human-Centered Artificial Intelligence, Stanford University},
  address     = {Stanford, CA},
  year        = {2024}
}

@article{MilgromWeber1982,
  author  = {Milgrom, Paul R. and Weber, Robert J.},
  title   = {A Theory of Auctions and Competitive Bidding},
  journal = {Econometrica},
  year    = {1982},
  volume  = {50},
  pages   = {1089--1122}
}

@misc{Mitchell2021,
  author       = {Mitchell, Melanie},
  title        = {Why {AI} Is Harder Than We Think},
  howpublished = {Working paper, arXiv:2104.12871},
  year         = {2021}
}

@article{MorrisShin2002,
  author  = {Morris, Stephen and Shin, Hyun Song},
  title   = {Social Value of Public Information},
  journal = {American Economic Review},
  year    = {2002},
  volume  = {92},
  pages   = {1521--1534}
}

@article{NandaRhodesKropf2013,
  author  = {Nanda, Ramana and Rhodes-Kropf, Matthew},
  title   = {Investment Cycles and Startup Innovation},
  journal = {Journal of Financial Economics},
  year    = {2013},
  volume  = {110},
  pages   = {403--418}
}

@article{NandaRhodesKropf2017,
  author  = {Nanda, Ramana and Rhodes-Kropf, Matthew},
  title   = {Financing Risk and Innovation},
  journal = {Management Science},
  year    = {2017},
  volume  = {63},
  pages   = {901--918}
}

@misc{NSF2024,
  author       = {{National Science Foundation}},
  title        = {Democratizing the Future of {AI} {R\&D}: {NSF} to Launch {National AI Research Resource} Pilot},
  howpublished = {Press release, January 24},
  year         = {2024}
}

@book{NVCA2026,
  author    = {{National Venture Capital Association (NVCA)}},
  title     = {{NVCA} 2026 Yearbook},
  publisher = {National Venture Capital Association (data provided by PitchBook)},
  address   = {Washington, DC},
  year      = {2026}
}

@book{PitchBookNVCA2026,
  author    = {{PitchBook and National Venture Capital Association (NVCA)}},
  title     = {{Q1} 2026 {PitchBook-NVCA} Venture Monitor},
  publisher = {PitchBook},
  address   = {Seattle, WA},
  year      = {2026}
}

@article{SahStiglitz1986,
  author  = {Sah, Raaj Kumar and Stiglitz, Joseph E.},
  title   = {The Architecture of Economic Systems: Hierarchies and Polyarchies},
  journal = {American Economic Review},
  year    = {1986},
  volume  = {76},
  pages   = {716--727}
}

@article{ScharfsteinStein1990,
  author  = {Scharfstein, David S. and Stein, Jeremy C.},
  title   = {Herd Behavior and Investment},
  journal = {American Economic Review},
  year    = {1990},
  volume  = {80},
  pages   = {465--479}
}

@incollection{Schmidt2025,
  author    = {Schmidt, Eric},
  title     = {The {San Francisco} Consensus},
  booktitle = {The Digitalist Papers, Vol. 2: The Economics of Transformative AI},
  editor    = {Susskind, Daniel and Brynjolfsson, Erik and Korinek, Anton and Pentland, Alex and Agrawal, Ajay},
  publisher = {Stanford Digital Economy Lab},
  year      = {2025},
  note      = {December 11}
}

@article{Seidman1983,
  author  = {Seidman, Stephen B.},
  title   = {Network Structure and Minimum Degree},
  journal = {Social Networks},
  year    = {1983},
  volume  = {5},
  pages   = {269--287}
}

@incollection{Shapley1953,
  author    = {Shapley, Lloyd S.},
  title     = {A Value for $n$-Person Games},
  booktitle = {Contributions to the Theory of Games, Vol. II},
  editor    = {Kuhn, Harold W. and Tucker, Albert W.},
  publisher = {Princeton University Press},
  address   = {Princeton, NJ},
  pages     = {307--317},
  year      = {1953}
}

@article{Sorensen2007,
  author  = {S{\o}rensen, Morten},
  title   = {How Smart Is Smart Money? {A} Two-Sided Matching Model of Venture Capital},
  journal = {Journal of Finance},
  year    = {2007},
  volume  = {62},
  pages   = {2725--2762}
}

@misc{TechCrunch2025a,
  author       = {{TechCrunch}},
  title        = {{Mira Murati's Thinking Machines Lab} Is Worth \$12{B} in Seed Round},
  howpublished = {July 15},
  year         = {2025}
}

@misc{TechCrunch2025b,
  author       = {{TechCrunch}},
  title        = {{VCs} Deploy ``Kingmaking'' Strategy to Crown {AI} Winners in Their Infancy},
  howpublished = {December 3},
  year         = {2025}
}

@misc{TheDecoder2025,
  author       = {{The Decoder}},
  title        = {{OpenAI} Co-Founder {Sutskever} Raises \$2 Billion for {AI} Startup with No Product},
  howpublished = {April (reporting the \emph{Financial Times})},
  year         = {2025}
}

@misc{Economist2026a,
  author       = {{The Economist}},
  title        = {{AI} Neolabs Are Raising Huge Sums. {Most} Have Little to Show for It},
  howpublished = {Business section, October 15},
  year         = {2026}
}

@misc{Economist2026b,
  author       = {{The Economist}},
  title        = {Pods for Demigods},
  howpublished = {Culture section, October 10 (published online October 8 as ``Superstar podcasts are Silicon Valley's way of talking to itself'')},
  year         = {2026}
}

@article{Veldkamp2006,
  author  = {Veldkamp, Laura L.},
  title   = {Media Frenzies in Markets for Financial Information},
  journal = {American Economic Review},
  year    = {2006},
  volume  = {96},
  pages   = {577--601}
}

@article{ZhangEtAl2021,
  author  = {Zhang, Ruijun and Yang, Xiaotong and Li, Nian and Khan, Muhammad Asif},
  title   = {Herd Behavior in Venture Capital Market: Evidence from {China}},
  journal = {Mathematics},
  year    = {2021},
  volume  = {9},
  pages   = {1509}
}

@techreport{JangKaplan2025,
  author      = {Jang, Young Soo and Kaplan, Steven N.},
  title       = {How Do Venture Capitalists Really Make Decisions? {Evidence} from Sourced Deals},
  institution = {National Bureau of Economic Research},
  type        = {NBER Working Paper},
  number      = {33483},
  year        = {2025}
}

@article{GompersKovnerLernerScharfstein2010,
  author  = {Gompers, Paul and Kovner, Anna and Lerner, Josh and Scharfstein, David},
  title   = {Performance Persistence in Entrepreneurship},
  journal = {Journal of Financial Economics},
  year    = {2010},
  volume  = {96},
  pages   = {18--32}
}

@article{MetrickYasuda2010,
  author  = {Metrick, Andrew and Yasuda, Ayako},
  title   = {The Economics of Private Equity Funds},
  journal = {Review of Financial Studies},
  year    = {2010},
  volume  = {23},
  pages   = {2303--2341}
}

@inproceedings{HoffmannEtAl2022,
  author    = {Hoffmann, Jordan and Borgeaud, Sebastian and Mensch, Arthur and Buchatskaya, Elena and Cai, Trevor and Rutherford, Eliza and de Las Casas, Diego and Hendricks, Lisa Anne and Welbl, Johannes and Clark, Aidan and others},
  title     = {Training Compute-Optimal Large Language Models},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {35},
  pages     = {30016--30030},
  year      = {2022}
}
"""
