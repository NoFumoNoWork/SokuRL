"""Isolated CP932 AST byte insertion; never import this parser in game workers."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def instrument(raw):
    from luaparser import ast,astnodes as n
    text=raw.decode('cp932','surrogateescape');tree=ast.parse(text)
    main=next(x for x in tree.body.body if isinstance(x,n.Function) and x.name.id=='main')
    loops=[x for x in main.body.body if isinstance(x,n.While)]
    if len(loops)!=1:raise ValueError('Expected one original main strategy loop')
    loop=loops[0];roots=[x for x in loop.body.body if isinstance(x,n.If)]
    if len(roots)!=1:raise ValueError('Expected one main-loop if/elseif strategy chain')
    offsets=[0]
    for ch in text:offsets.append(offsets[-1]+len(ch.encode('cp932','surrogateescape')))
    edits=[];branches=[]
    def insert(block,code):
        if block.first_token is None:raise ValueError('Empty unpositioned branch')
        edits.append((offsets[block.first_token.start],code))
    insert(loop.body,b'__strategy_probe("LOOP",0); ')
    def nested(block,parent):
        for node in block.body:
            if isinstance(node,n.If):visit(node,parent,False)
            elif isinstance(node,(n.While,n.Repeat,n.Fornum,n.Forin,n.Do)):
                nested(node.body,parent)
    def visit(node,parent,root):
        while True:
            branch_id=len(branches)+1
            condition=text[node.test.first_token.start:node.test.last_token.stop+1]
            branches.append(dict(branch_id=branch_id,parent=parent,root=root,
                line=node.first_token.line,body_line=node.body.first_token.line,
                body_end_line=node.body.last_token.line,condition=condition))
            insert(node.body,f'__strategy_probe("BRANCH",{branch_id}); '.encode())
            nested(node.body,branch_id)
            other=node.orelse
            if isinstance(other,n.ElseIf):node=other;continue
            if other is not None:
                branch_id=len(branches)+1
                branches.append(dict(branch_id=branch_id,parent=parent,root=root,
                    line=other.first_token.line,body_line=other.first_token.line,
                    body_end_line=other.last_token.line,condition='else'))
                insert(other,f'__strategy_probe("BRANCH",{branch_id}); '.encode())
                nested(other,branch_id)
            break
    visit(roots[0],None,True)
    patched=raw
    for position,addition in sorted(edits,reverse=True):patched=patched[:position]+addition+patched[position:]
    return patched,dict(schema='lua_strategy_branch_probe_v1',
        original_sha256=hashlib.sha256(raw).hexdigest(),instrumented_sha256=hashlib.sha256(patched).hexdigest(),
        main_loop_line=loop.first_token.line,branches=branches,
        root_strategy_branches=sum(b['root'] for b in branches),
        boundary='LOOP before key maintenance and condition evaluation; BRANCH before body execution',
        editing='Insertion only, no removed/reordered original source bytes, no added newlines')


def main():
    p=argparse.ArgumentParser();p.add_argument('--site',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();root=Path(__file__).resolve().parents[2]
    if not args.site.resolve().is_relative_to(root/'rl/.tools'):raise ValueError('Existing isolated parser only')
    if not args.output.resolve().is_relative_to(root/'rl/runs'):raise ValueError('Project-local experiment only')
    sys.path.insert(0,str(args.site.resolve()));args.output.mkdir(parents=True,exist_ok=False)
    patched,metadata=instrument(args.source.read_bytes())
    (args.output/'instrumented.lua').write_bytes(patched)
    (args.output/'branches.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps(dict(branches=len(metadata['branches']),root_branches=metadata['root_strategy_branches'])))


if __name__=='__main__':main()
